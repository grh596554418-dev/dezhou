"""Read-only, chronological opponent forecasts. Persist anonymous aggregates only."""
from collections import Counter, defaultdict
from contextlib import closing
from datetime import datetime
import json
from math import log, isfinite
from pathlib import Path

from . import batch115 as batch, profiles132 as base
from .history import action_profiles, postscan67, raise_responses as pre, scope94, store


OUTCOMES = dict.fromkeys(("vpip","pfr","three_bet","cbet","all_in","call_all_in"),("yes","no"))
OUTCOMES.update(vs_raise=("fold","call","raise"),size=("<=half","<=pot",">pot"))


def _fish(raw, roster):
    # A game flag, total remaining or final payout cannot identify a pre-hand holder.
    proof = raw.get("reviewed_squid_before")
    if not isinstance(proof,dict) or proof.get("verified") is not True:
        return {}
    flags = proof.get("by_ordinal")
    if not isinstance(flags,dict) or not set(flags)<=set(map(str,roster)):
        return {}
    return {int(k):"held" if v else "open" for k,v in flags.items() if type(v)==bool}


def _actions(h,roster,first,post,recovered,hero):
    people = {r["ordinal"]:r for r in roster}
    pos = action_profiles.observed_positions(roster,h["button_seat"],first) or {}
    raw = json.loads(h["raw_json"])
    fish = _fish(raw,people) if h["mode"]=="classic_squid" else {}
    rows = []
    def add(actor,metric,value,**extra):
        person = people[actor]
        player = person["player_id"]
        if type(player)!=int or player==hero or person["observed_name"].casefold()=="zoom11":
            return
        if type(value)==bool:
            value = "yes" if value else "no"
        if value not in OUTCOMES[metric]:
            raise ValueError("Unknown response")
        rows.append(dict(player=player,position=pos.get(actor),fish=fish.get(actor),
                         metric=metric,action=value,**extra))

    invested = dict.fromkeys(people,h["sb"])
    voluntary = defaultdict(set)
    opener = None
    for street in ("preflop","flop","turn","river"):
        paid = Counter()
        high = raises = 0
        facing = None
        for event in (first if street=="preflop" else [e for e in post if e["street"]==street]):
            p,k = event["roster_ordinal"],event["kind"]
            if k=="refund":
                continue
            if street=="preflop":
                delta = (event["amount"]-paid[p] if k=="raise" else
                         event["amount"] if k in ("blind","call") else 0)
                if k!="blind":
                    voluntary[p].add(k)
            else:
                delta = postscan67._amount(event,raw if recovered else None,people[p],high,paid[p])
            stack = people[p]["stack_start"]
            due = high-paid[p]
            if stack is not None and (invested[p]+delta>stack or invested[p]>=stack):
                raise ValueError("Impossible stack")
            if k!="blind" and stack is not None:
                add(p,"all_in",invested[p]+delta==stack)
            if street=="flop" and p==opener and high==0:
                add(p,"cbet",k=="bet")
            if facing and due>0:
                raiser,size = facing
                add(p,"vs_raise",k,street=street,size=size,kind="first" if raises==1 else "reraise")
                if street=="preflop" and raises==1 and (stack is None or invested[p]+due<stack):
                    add(p,"three_bet",k=="raise")
                if (people[raiser]["stack_start"]==invested[raiser] and stack is not None
                        and stack>=invested[p]+due and k in ("call","fold")):
                    add(p,"call_all_in",k=="call")
            if k in ("raise","bet"):
                size,_ = pre.bands(delta-due,sum(invested.values()),None,h["bb"])
                add(p,"size",size)
                facing = p,size
                raises += 1
                if street=="preflop":
                    opener = p
            paid[p] += delta
            invested[p] += delta
            high = max(high,paid[p])
    for actor,kinds in voluntary.items():
        add(actor,"vpip",bool(kinds & {"call","raise"}))
        add(actor,"pfr","raise" in kinds)
    return rows


def _snapshot(path,squid,bb,cutoff):
    game = base._scope(squid,bb)
    cutoff = store.utc_now() if cutoff is None else cutoff
    if datetime.fromisoformat(cutoff).utcoffset() is None:
        raise ValueError("Expected an offset-aware cutoff")
    with closing(store.connect(Path(path),read_only=True)) as db:
        db.execute("BEGIN")
        store.assert_history(db)
        hero = store.exact_player(db,"wepoker","Zoom11")
        mark = db.execute("SELECT julianday(?)",(cutoff,)).fetchone()[0]
        if mark is None:
            raise ValueError("Invalid cutoff")
        links = [dict(hand_id=r["id"],game=game,source_sha256=r["video"] or r["sha256"],
                      source_archive_sha256=r["sha256"],source_label=r["legacy_source"])
                 for r in db.execute("""SELECT h.id,s.sha256,h.legacy_source,
                     json_extract(a.details_json,'$.video_sha256') video
                     FROM hands h JOIN sources s ON s.id=h.source_id LEFT JOIN audits a
                     ON a.hand_id=h.id AND a.code='reviewed_preflop_seats_corrected'
                     WHERE (h.sb,h.bb,h.mode)=(?,?,?)""",game)]
        bound,_,_ = scope94.bind(links,game)
        sources = {r["hand_id"]:r["_source_group94"] for r in bound}
        rows = []
        def closed(h,roster,first,recovered):
            hand = h["id"]
            if hand not in sources:
                return
            imported,last,blocked = db.execute("""SELECT julianday(s.imported_utc),
                max(julianday(a.created_utc)),max(CASE WHEN a.code='settlement_lead_unverified'
                OR (a.id IS NOT NULL AND julianday(a.created_utc) IS NULL) THEN 1 ELSE 0 END)
                FROM sources s LEFT JOIN audits a ON a.hand_id=? WHERE s.id=?""",
                (hand,h["source_id"])).fetchone()
            if imported is None or blocked:
                return
            at = max(h["as_of"],imported,last or 0)
            if at>=mark:
                return
            try:
                if not base._settled(db,h):
                    return
                post = list(db.execute("SELECT * FROM events WHERE hand_id=? AND street!='preflop' ORDER BY seq",(hand,)))
                samples = _actions(h,roster,first,post,recovered,hero)
            except (KeyError,TypeError,ValueError,IndexError,ArithmeticError):
                return
            rows.extend(dict(r,at=at,hand=hand,source=sources[hand]) for r in samples)
        for _ in pre.scan(path,game,cutoff,"",connection=db,exclude_hero=True,closed253=closed):
            pass
    return rows


def _counts(rows):
    return dict(n=len(rows),hands=len({r["hand"] for r in rows}),sources=len({r["source"] for r in rows}))


def _fit(rows,group=None):
    by_metric = defaultdict(list)
    for r in rows:
        by_metric[r["metric"]].append(r)
    result = {}
    for key,items in by_metric.items():
        counts = _counts(items)
        n = counts["hands"]
        if n<base.MIN_HANDS or counts["sources"]<2:
            continue
        votes = Counter()
        weights = Counter(r["hand"] for r in items)
        for r in items:
            votes[r["action"]] += 1/weights[r["hand"]]
        outcomes = OUTCOMES[key]
        if group is None:
            probs = {k:(votes[k]+1)/(n+len(outcomes)) for k in outcomes}
        else:
            prior = group[key]["probabilities"]
            probs = {k:(votes[k]+base.PSEUDO*prior[k])/(n+base.PSEUDO) for k in outcomes}
        result[key] = dict(**counts,probabilities=probs)
    return result


def _split(rows):
    # Entire connected source groups are held out, including all ties at the boundary.
    starts = {}
    for r in rows:
        s = r["source"]
        starts[s] = min(r["at"],starts.get(s,r["at"]))
    if len(starts)<4:
        return rows,[]
    cutoff = sorted(starts.values())[-2]
    earlier = [r for r in rows if r["at"]<cutoff]
    later = [r for r in rows if starts[r["source"]]>=cutoff]
    if {r["hand"] for r in earlier} & {r["hand"] for r in later}:
        raise ValueError("Overlapping hands")
    return earlier,later


def _evaluate(rows):
    train,test = _split(rows)
    model = _fit(train)
    layers = {}
    for key in ("player","position","fish"):
        groups = defaultdict(list)
        for r in train:
            if r[key] is not None:
                groups[r[key]].append(r)
        layers[key] = {k:fit for k,items in groups.items() if (fit:=_fit(items,model))}
    metrics = {}
    for key in OUTCOMES:
        support = [r for r in train if r["metric"]==key]
        held = [r for r in test if r["metric"]==key]
        levels = Counter()
        scores = Counter()
        for r in held:
            if key not in model:
                levels["missing"] += 1
                continue
            level,fit = "group",model[key]
            for layer in ("player","fish","position"):
                candidate = layers[layer].get(r[layer],{}).get(key)
                if candidate:
                    level,fit = layer,candidate
                    break
            levels[level] += 1
            for label,bucket in (("group",model[key]),("candidate",fit)):
                p = bucket["probabilities"]
                scores[label+"_brier"] += sum((x-int(k==r["action"]))**2 for k,x in p.items())
                scores[label+"_logloss"] -= log(p[r["action"]])
        n = len(held)-levels["missing"]
        metrics[key] = dict(train=_counts(support),holdout=_counts(held),levels=dict(levels),
                            scored=n,scores={k:v/n for k,v in scores.items()} if n else None,
                            observed=dict(Counter(r["action"] for r in support)))
    summary = dict(total=_counts(rows),train=_counts(train),holdout=_counts(test),
                   dropped_late=len(rows)-len(test)-len(train),
                   latest_train=max((r["at"] for r in train),default=None),
                   first_holdout=min((r["at"] for r in test),default=None),
                   known_fish_hands=len({r["hand"] for r in train if r["fish"]}),
                   personal_profiles=len(layers["player"]))
    return dict(summary=summary,model=model,positions=layers["position"],fish=layers["fish"],
                persons=list(layers["player"].values()),
                metrics=metrics,response_model=base.fit([r for r in train if r["metric"]=="vs_raise"]),
                status="screened" if any(m["scored"] for m in metrics.values()) else "insufficient")


def audit(db,*,squid=False,bb=6,cutoff=None):
    base._scope(squid,bb)
    result = _evaluate([] if db is None else _snapshot(db,squid,bb,cutoff))
    if db is None:
        result["status"] = "not_provided"
    result.update(schema=253,squid=squid,bb=bb,cutoff=cutoff,
                  time_basis="latest_observed_import_review_utc_julian",auto_deploy=False)
    return dict(result,digest=batch._digest(result))


def checked(data,squid,bb):
    body = dict(data)
    digest = body.pop("digest",None)
    if (digest!=batch._digest(body) or body["schema"]!=253 or body["squid"] is not squid
            or body["bb"]!=bb or body["status"] not in ("screened","insufficient","not_provided")):
        raise ValueError("Incompatible opponent audit")
    for model in (body["model"],*body["positions"].values(),*body["fish"].values(),*body["persons"]):
        for metric,values in model.items():
            p = values["probabilities"]
            if (metric not in OUTCOMES or set(p)!=set(OUTCOMES[metric])
                    or not all(isfinite(x) and 0<=x<=1 for x in p.values())
                    or abs(sum(p.values())-1)>1e-8 or values["sources"]<2
                    or not values["n"]>=values["hands"]>=base.MIN_HANDS):
                raise ValueError("Invalid opponent frequencies")
    return data
