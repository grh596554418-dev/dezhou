"""Leave-one-source-out diagnostic for postflop responses, without changing the history."""
from collections import Counter,defaultdict
from contextlib import closing
import json
from math import fsum,isclose
from pathlib import Path
import re,sys
from poker_ai_pro.history import store,response_models as rm
from poker_ai_pro.history.raise_responses import shrunk_response

CUTOFF="2026-12-14T00:00:00+08:00"
ACTIONS=("fold","call","raise")
MODELS=("prior","group","group_personal")


def split(rows):
    """Coalesce all connected original-file, archive, session and hand identifiers."""
    owner={}
    links=[]
    for i,r in enumerate(rows):
        source=r.get("source_sha256")
        archive=r.get("source_archive_sha256") or source
        if not source or not rm.training_allowed(r) or archive in rm.HELD_OUT_SOURCES:
            raise ValueError("Unreviewed or reserved source in diagnostic")
        tokens=[("source",source),("source",archive),("hand",r["hand_id"])]
        session=re.search(r"\d{8}_\d{4}(?:\d\d)?",r.get("source_label") or "")
        if session:
            tokens.append(("session",session[0]))
        links.append(i)
        for key in tokens:
            node=owner.setdefault(key,i)
            while links[node]!=node:
                node=links[node]
            links[node]=i
    result=defaultdict(list)
    for i,r in enumerate(rows):
        while links[i]!=i:
            i=links[i]
        result[i].append(r)
    return list(result.values())


def predict(train,r):
    from poker_ai_pro.history.postmix67 import mixes
    # Deliberately cheap, frozen frequency proxy. No observed target action or cards.
    c=Counter(x["action"] for x in train if x["street"]==r["street"]
        and (x["active"]>2)==(r["active"]>2) and x["raise_number"]==r["raise_number"])
    prior=tuple((c[k]+1)/(sum(c.values())+3) for k in ACTIONS)
    params=dict(street=r["street"],kind=r["raise_number"],active=r["active"],
                position=r["position"],prior=r["prior_call"],size=r["size"],depth=r["depth"])
    anonymous,_,_=mixes(train,player=None,**params)
    group,personal,_=mixes(train,player=r["player_id"],**params)
    estimates=prior,shrunk_response(prior,anonymous),shrunk_response(shrunk_response(prior,group),personal)
    if any(not isclose(sum(p),1.) or min(p)<0 for p in estimates):
        raise ValueError("Invalid action probabilities")
    return estimates,bool(anonymous[0]),bool(personal[0]),bool(c)


def aggregate(items):
    return dict(opportunities=len(items),hands=len({r[0] for r in items}),
                group_uses=sum(r[2] for r in items),personal_uses=sum(r[3] for r in items),
                without_matching_prior=sum(not r[4] for r in items),
                brier={k:fsum(x[1][i] for x in items)/len(items)
                       for i,k in enumerate(MODELS)} if items else None)


def score(rows):
    if len({(r['hand_id'],r['seq']) for r in rows})!=len(rows) or any(r["action"] not in ACTIONS for r in rows):
        raise ValueError("Invalid or duplicate action")
    folds=split(rows)
    out=dict(source_groups=len(folds),hands=len({r['hand_id'] for r in rows}),opportunities=len(rows))
    if len(folds)<2:
        return dict(out,status="insufficient_independent_sources")
    results=[]
    streets=defaultdict(list)
    all_scores=[]
    for index,test in enumerate(folds):
        train=[x for i,group in enumerate(folds) if i!=index for x in group]
        scores=[]
        for row in test:
            forecasts,g,p,c=predict(train,row)
            losses=[fsum((prob-(action==row['action']))**2 for prob,action in zip(probs,ACTIONS)) for probs in forecasts]
            item=row['hand_id'],losses,g,p,c
            scores.append(item)
            streets[row["street"]].append(item)
        results.append(dict(fold=index+1,train_opportunities=len(train),**aggregate(scores)))
        all_scores.extend(scores)
    return dict(out,status="diagnostic_only",folds=results,overall=aggregate(all_scores),
                streets={k:aggregate(streets[k]) for k in ("flop","turn","river")})


def report(path):
    from poker_ai_pro.history.postscan67 import scan
    with closing(store.connect(path,read_only=True)) as db:
        db.execute("BEGIN")
        rows=list(scan(path,rm.GAME,CUTOFF,"",connection=db))
    return dict(cutoff=CUTOFF,game=rm.GAME,result=score(rows),method=[
        "Reserved sources excluded. Leave one connected archive/video/session group out at a time.",
        "Not a chronological split. Identities use current reviewed mappings. Unrecorded source overlaps cannot be excluded.",
        "Fixed prior per fold = training frequencies by street, heads-up versus multiway and bet versus raise, plus one per class. Empty strata use uniform probabilities.",
        "Actual postmix67 updates on this proxy prior. Group hides identity; group_personal provides it. No card-strength engine prior, EV or profit evaluation.",
        "Brier = mean sum of squared errors over fold/call/raise. Lower is better. Opportunities within hands and sources are dependent; report folds separately.",
        "No profile changes or automatic publication. No personal-use observations means no estimate of personal benefit."])


if __name__=="__main__":
    data=report(Path(sys.argv[1]))
    Path("poker_ai_pro_reports/forecast67.json").write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf8")
    print(data['result'])
