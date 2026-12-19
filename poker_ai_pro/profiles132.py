"""Read-only observed responses. Export only anonymous, shrunk group statistics."""
from collections import Counter,defaultdict
from contextlib import closing
from datetime import datetime
from hashlib import blake2b
import json
from math import isfinite
from pathlib import Path

from . import batch115,bots113
from .history import approved66,postscan67,raise_responses,scope94,store
from .history.calibration77 import ACTIONS
from .g54.poker_math.settlement import capped_fee


PRIOR=(.55,.38,.07)  # Explicit weak reference for facing a bet, not a population estimate.
MIN_HANDS=4
PSEUDO=24


def _scope(squid,bb):
    if type(squid)!=bool or type(bb)!=int or bb not in (4,6):
        raise ValueError("Expected standard or classic squid at 2/4 or 3/6")
    return bb//2,bb,"classic_squid" if squid else "standard"


def _settled(db,h):
    """Replay reviewed contributions; require observed payout or all-seat legacy nets.

    Incomplete or ambiguous streets, unverifiable refunds, and unsupported split
    settlement shapes are rejected. A reconstructed refund is not a player action.
    """
    hand=h["id"]
    roster=list(db.execute("SELECT * FROM roster WHERE hand_id=? ORDER BY ordinal",(hand,)))
    events=list(db.execute("SELECT * FROM events WHERE hand_id=? ORDER BY seq",(hand,)))
    if any(e["seq"]!=i or e["kind"]!="refund" and e["provenance"]!="imported"
           for i,e in enumerate(events,1)):
        return None
    first=[e for e in events if e["street"]=="preflop"]
    if events[:len(first)]!=first:
        return None
    rs=[r for r in roster if r["dealt"]!=0]
    raw=None
    if not raise_responses._layout(rs):
        recovered=approved66.lookup(h,roster,first)
        if not recovered:
            return None
        rs,first,_=recovered
        raw=json.loads(h["raw_json"])
    players={r["ordinal"]:r for r in rs}
    paid=dict.fromkeys(players,h["sb"])
    live=set(players)
    if len(live)<2:
        return None
    cursor=len(first)
    # Use the existing strict postflop sequence validator as well as reconstructing
    # the amount ledger below. It raises on invalid actions instead of imputing them.
    if cursor<len(events):
        flow=Counter()
        list(postscan67._extract(db,h,None,flow))
        if any(not flow[e["street"]+"_complete"] for e in events[cursor:]):
            return None
    for street in ("preflop","flop","turn","river"):
        rows=first if street=="preflop" else [e for e in events if e["street"]==street]
        committed=Counter()
        high=0
        for e in rows:
            actor=e["roster_ordinal"]
            if actor not in live:
                return None
            kind=e["kind"]
            if kind=="fold":
                live.remove(actor)
            if kind=="refund":
                delta=max((v for s,v in committed.items() if s!=actor),default=0)-committed[actor]
                if delta>=0 or -delta!=e["amount"] or e["seq"]!=len(events):
                    return None
            elif street=="preflop":
                delta=(e["amount"]-committed[actor] if kind=="raise" else
                       e["amount"] if kind in ("blind","call") else 0)
            else:
                delta=postscan67._amount(e,raw,players[actor],high,committed[actor])
            paid[actor]+=delta
            committed[actor]+=delta
            high=max(high,committed[actor])
    if not live or (len(live)>1 and events[-1]["street"]!="river"):
        return None
    gross=sum(paid.values())
    fee=capped_fee(gross,h["bb"],"floor")
    proof=json.loads(h["settlement_json"] or "{}")
    if proof:
        pot=proof.get("gross_contested",proof.get("pot"))
        payout=proof.get("poker_payout",proof.get("payout"))
        if type(pot)!=int or type(payout)!=int or pot!=gross or pot-payout!=fee:
            return None
        winner=proof.get("winner_seat")
        if winner is not None and winner not in {players[p]["seat"] for p in live}:
            return None
        return "observed_payout"
    if not raw or raw["hand"]["pot"]!=gross:
        return None
    nets={s:raw["hand_players"][s-1]["net"] for s in players}
    if any(type(net)!=int for net in nets.values()) or sum(nets.values())!=-fee:
        return None
    for s,net in nets.items():
        if net+paid[s]<0 or s not in live and net+paid[s]!=0:
            return None
    return "reconstructed_full_nets"


def _snapshot(path,squid,bb,cutoff):
    game=_scope(squid,bb)
    requested_cutoff=cutoff
    cutoff=store.utc_now() if cutoff is None else cutoff
    if not isinstance(cutoff,str) or datetime.fromisoformat(cutoff).utcoffset() is None:
        raise ValueError("A UTC offset is required for the history cutoff")
    with closing(store.connect(Path(path),read_only=True)) as db:
        db.execute("BEGIN")
        store.assert_history(db)
        mark=db.execute("SELECT julianday(?)",(cutoff,)).fetchone()[0]
        if mark is None:
            raise ValueError("Invalid cutoff")
        all_hands=db.execute("SELECT count(*) FROM hands").fetchone()[0]
        scoped=db.execute("SELECT count(*) FROM hands WHERE (sb,bb,mode)=(?,?,?)",game).fetchone()[0]
        pre=raise_responses.scan(path,game,cutoff,"",connection=db,exclude_hero=True)
        post=postscan67.scan(path,game,cutoff,"",connection=db)
        rows=[dict(r,street="preflop") for r in pre]+list(post)
        # Link sources even through hands which supplied no usable response.
        links=[]
        for row in db.execute("""SELECT h.id,s.sha256,h.legacy_source,
            json_extract(a.details_json,'$.video_sha256') video
            FROM hands h JOIN sources s ON s.id=h.source_id
            LEFT JOIN audits a ON h.id=a.hand_id AND a.code='reviewed_preflop_seats_corrected'
            WHERE (h.sb,h.bb,h.mode)=(?,?,?)""",game):
            links.append(dict(hand_id=row["id"],game=game,source_sha256=row["video"] or row["sha256"],
                              source_archive_sha256=row["sha256"],source_label=row["legacy_source"]))
        bound,_,scope=scope94.bind(rows+links,game)
        grouped=defaultdict(list)
        for row in bound:
            if "seq" in row and row["action"] in ACTIONS and type(row["player_id"])==int:
                grouped[row["hand_id"]].append(row)
        used=[]
        proofs=Counter()
        for hand,items in grouped.items():
            h=db.execute("""SELECT h.*,s.sha256 FROM profile_hands h JOIN sources s ON s.id=h.source_id
                            WHERE h.id=?""",(hand,)).fetchone()
            info=db.execute("""SELECT max(julianday(a.created_utc)),julianday(s.imported_utc),
                   max(CASE WHEN a.code='settlement_lead_unverified' THEN 1 ELSE 0 END)
                   FROM hands h JOIN sources s ON s.id=h.source_id
                   LEFT JOIN audits a ON a.hand_id=h.id WHERE h.id=?""",(hand,)).fetchone()
            if not h or info[2] or info[1] is None:
                continue
            # Do not backdate recovered information to the date the cards were dealt.
            ready=max(items[0]["as_of_julian"],info[0] or 0.,info[1])
            if ready>=mark:
                continue
            try:
                proof=_settled(db,h)
            except (TypeError,KeyError,IndexError,ValueError,ArithmeticError):
                proof=None
            if not proof or len({r["seq"] for r in items})!=len(items):
                continue
            proofs[proof]+=1
            for r in items:
                used.append(dict(hand=hand,seq=r["seq"],at=ready,source=r["_source_group94"],
                    street=r["street"],size=r["size"],kind=r["raise_number"],action=r["action"]))
    counts=dict(database_hands=all_hands,game_hands=scoped,prescreen_hands=len(grouped),
                prescreen_opportunities=sum(map(len,grouped.values())),usable_hands=sum(proofs.values()),
                opportunities=len(used),sources=len({r["source"] for r in used}),proofs=dict(proofs),
                cutoff=requested_cutoff,scope=scope["scope_game"])
    return used,counts


def _levels(row):
    return ("all",row["street"],"/".join((row["street"],row["kind"],row["size"])))


def fit(rows):
    """Count opportunities, cap each hand at one effective vote per bucket."""
    groups=defaultdict(list)
    for r in rows:
        for key in _levels(r):
            groups[key].append(r)
    model={}
    for key,items in sorted(groups.items()):
        hands=Counter(r["hand"] for r in items)
        n=len(hands)
        sources=len({r["source"] for r in items})
        if n<MIN_HANDS or sources<2:
            continue
        counts=Counter()
        for r in items:
            counts[r["action"]]+=1/hands[r["hand"]]
        model[key]=dict(hands=n,opportunities=len(items),sources=sources,
                        weight=n/(n+PSEUDO),
                        probabilities=[(counts[action]+PSEUDO*p)/(n+PSEUDO)
                                       for action,p in zip(ACTIONS,PRIOR)])
    return model


def predict(model,row):
    for key in reversed(_levels(row)):
        if key in model:
            return key,model[key]["probabilities"]
    return "prior",list(PRIOR)


def pool(db,*,squid=False,bb=6,cutoff=None):
    _scope(squid,bb)
    if db is None:
        return dict(schema=132,status="not_provided",squid=squid,bb=bb)
    rows,summary=_snapshot(db,squid,bb,cutoff)
    model=fit(rows)
    status="shrunk" if model else "insufficient"
    result=dict(schema=132,status=status,squid=squid,bb=bb,summary=summary,model=model,
                reference=list(PRIOR),prior_hands=PSEUDO,actions=list(ACTIONS),
                basis="reviewed_real_responses",application="anonymous_simulation_only")
    return dict(result,digest=batch115._digest(result))


def checked(data,squid,bb):
    body=dict(data)
    digest=body.pop("digest",None)
    if (digest!=batch115._digest(body) or body["schema"]!=132 or body["squid"] is not squid
            or body["bb"]!=bb or body["status"]!="shrunk" or
            not (body["model"] or body.get("profile253",{}).get("model"))):
        raise ValueError("Expected a compatible, frozen historical opponent pool")
    for row in body["model"].values():
        p=row["probabilities"]
        if len(p)!=3 or not all(isfinite(x) and 0<=x<=1 for x in p) or abs(sum(p)-1)>1e-8:
            raise ValueError("Invalid opponent frequencies")
    return body["model"]


def attach253(pool,audit):
    """Freeze only training statistics. Never copy pooled full-history or validation data."""
    from . import profiles253
    profiles253.checked(audit,pool["squid"],pool["bb"])
    if not audit.get("model") and not audit.get("response_model"):
        return None
    result=dict(schema=132,status="shrunk",squid=pool["squid"],bb=pool["bb"],
                model=audit.get("response_model",{}),
                profile253={k:audit[k] for k in ("model","positions","fish","persons") if k in audit})
    return dict(result,digest=batch115._digest(result))


def recipe253(v,profile,holders,seed=0):
    """Convert anonymous frequencies to bounded policy shifts, not unconditional moves."""
    cfg=bots113.parameters("profile")
    used={}
    persons=profile.get("persons",[])
    person=persons[(seed+v.seat)%len(persons)] if persons else {}
    def delta(metric,choice,prior):
        row=profile.get("model",{}).get(metric)
        if not row:
            return 0.
        segment="held" if holders is not None and v.seat in holders else "open"
        groups=[("position",profile.get("positions",{}).get(v.position,{}))]
        if holders is not None:
            groups.append(("fish",profile.get("fish",{}).get(segment,{})))
        # Both strata can describe the same hands; do not count a hand twice.
        scope,entry=max([("population",row)]+[(k,m[metric]) for k,m in groups if metric in m],
                        key=lambda item:0 if item[0]=="population" else item[1]["hands"])
        if metric in person:
            scope,entry="anonymous_player",person[metric]
        weight=row["hands"]/(row["hands"]+PSEUDO)
        p=entry["probabilities"][choice]
        used[metric]=dict(scope=scope,hands=entry["hands"],weight=weight)
        return (p-prior)*weight

    if not v.board and not any(e.seat==v.seat for e in v.history):
        cfg["tightness"]-=.42*delta("vpip","yes",.25)
        if not v.raises:
            cfg["aggression"]+=.9*delta("pfr","yes",.16)
        elif v.raises==1:
            cfg["aggression"]+=delta("three_bet","yes",.08)
    if v.due and v.raises:
        cfg["tightness"]+=.42*delta("vs_raise","fold",.55)
        cfg["aggression"]+=delta("vs_raise","raise",.07)
        if v.facing and not v.stacks[v.facing[2]-1]:
            cfg["tightness"]-=.32*delta("call_all_in","yes",.33)
    if v.street=="flop" and not v.high and not any(
            e.seat==v.seat and e.street=="flop" for e in v.history):
        aggressor=next((e.seat for e in reversed(v.history)
                        if e.street=="preflop" and e.target>e.high),None)
        if v.seat==aggressor:
            cfg["aggression"]+=delta("cbet","yes",.55)
    if v.minimum is not None:
        cfg["size"]+=.8*delta("size",">pot",.10)-.45*delta("size","<=half",.35)
        cfg["shove_bb"]+=24*delta("all_in","yes",.05)
    for key,(low,high) in bots113.LIMITS.items():
        cfg[key]=max(low,min(high,cfg[key]))
    return cfg,used


def compare253(v,*,seed,hand,holders=None,profile=None):
    """Counterfactual moves on one immutable actor view with common random draws."""
    from .hand112 import _decision
    result={}
    for style in bots113.TRAINING_STYLES:
        cfg=recipe253(v,profile or {},holders,seed)[0] if style=="profile" else style
        move=bots113.make_bot(cfg,seed=seed,hand=hand,holders=holders)(v)
        result[style]=list(_decision(v,move))
    return result


def profiled253(profile,*,seed,hand,holders,records):
    def choose(v):
        cfg,used=recipe253(v,profile,holders,seed)
        move=bots113.make_bot(cfg,seed=seed,hand=hand,holders=holders)(v)
        row=dict(seq=len(v.history)+1,seat=v.seat,street=v.street,
                 inputs=used,recipe=cfg,action=list(move),
                 basis="history" if used else "conservative_prior")
        if not records:
            row["comparison"]=compare253(v,seed=seed,hand=hand,holders=holders,profile=profile)
        records.append(row)
        return move
    return choose


def opponent(model,style,*,seed,hand,holders=None):
    """Perturb only an observed response opportunity, never opening or checking."""
    base=bots113.make_bot(style,seed=seed,hand=hand,holders=holders)
    def choose(v):
        action=base(v)
        if not v.due or not v.facing or not v.raises:
            return action
        size,_=raise_responses.bands(v.facing[0],v.facing[1],None,v.bb)
        key,probs=predict(model,dict(street=v.street,kind="first" if v.raises==1 else "reraise",size=size))
        if key=="prior":
            return action
        local=sum(e.seat==v.seat for e in v.history)
        key_bytes=f"profiles132/{seed}/{hand}/{v.seat}/{local}".encode()
        u=int.from_bytes(blake2b(key_bytes,digest_size=8).digest(),"big")/2**64
        # Move one bounded slice of each overrepresented reference outcome
        # to underrepresented ones. Keep the private-card policy otherwise.
        index=0 if action[0]=="FOLD" else 1 if action[1]<=v.call else 2
        extra=PRIOR[index]-probs[index]
        if extra<=0 or u>=min(.25,extra/PRIOR[index]):
            return action
        deficits=[max(0.,p-q) for p,q in zip(probs,PRIOR)]
        destination=(u/min(.25,extra/PRIOR[index]))*sum(deficits)
        if destination<deficits[0]:
            return "FOLD",0
        if destination<deficits[0]+deficits[1] or v.minimum is None:
            return "CALL",v.call
        return ("ALL_IN" if v.minimum==v.ceiling else "RAISE"),v.minimum
    return choose
