"""Offline action contrasts on deterministic V115 batches. No database writes.

Each comparison changes one decision. It repeats the deal and the bots' common
random streams, then lets all policies react. These are overlapping diagnostic
comparisons, not additive estimates of a policy change or proof of a leak.
"""
from collections import defaultdict
from hashlib import sha256
import heapq
from math import isclose, sqrt

from . import batch115
from .bots113 import build_policy
from .hand112 import play
from .pf_ranges import hand_class
from .seat_rules import CLOCKWISE_SEATS
from .table111 import SEATS


def _alternative(e):
    if e.kind=="FOLD":
        return "CALL",min(e.high,e.ceiling)
    if e.kind=="CALL" or (e.kind=="ALL_IN" and e.due and e.target<=e.high):
        return "FOLD",0
    if e.kind=="CHECK":
        if e.minimum is None:
            return None
        return ("ALL_IN" if e.minimum==e.ceiling else "RAISE" if e.high else "BET"),e.minimum
    return ("CALL" if e.due else "CHECK"),min(e.high,e.ceiling)


def _pressure(e):
    if not e.due:
        return "free"
    if e.high>=e.ceiling:
        return "stack_at_risk"
    return "pot_or_more" if e.due>=e.pot else "below_pot"


def _owners(before,result):
    if before is None or len(result.main_winners)!=1:
        return before
    return before | set(result.main_winners)


def _continuation(holders,seat):
    # Net transfer in BB given exchangeable future acquirers. A one-seat
    # remainder gives -48 exactly, including the hand that closes a round.
    if holders is None:
        return 0.
    return 6. if seat in holders else 6.-54./(9-len(holders))


def _contrast(d,actual,policy,index,move,holders):
    ev = actual.events[index]
    def intervention(v):
        if len(v.history)==index:
            if v.seat!=ev.seat or v.history!=actual.events[:index]:
                raise ArithmeticError("Decision prefix failed to replay")
            return move
        return policy(v)
    other = play(d,intervention,stacks=actual.stacks)
    if len(other.events)<=index:
        raise ArithmeticError("Comparison did not reach decision")
    s = ev.seat
    chips = (actual.net[s]-other.net[s])/d.bb
    squid = _continuation(_owners(holders,actual),s)-_continuation(_owners(holders,other),s)
    return chips,squid


def snapshot(d,result,index,holders=None):
    """Build a synthetic DEMO prefix. Never pass future cards, RNG or results."""
    event = result.events[index]
    seat = event.seat
    v = d.view(seat,event.street)
    remaining = [result.stacks[s]-cost for s,cost in enumerate(d.forced,1)]
    commits = [cost-d.ante for cost in d.forced] if event.street=="preflop" else [0]*9
    actions,route = [],[]
    for i,e in enumerate(result.events[:index],1):
        a = dict(seat=e.seat,street=e.street)
        if e.paid:
            a["amount"] = e.paid
            kind = "call" if e.target<=e.high else "raise" if e.high else "bet"
            actions.append(dict(a,kind="wager",semantics="incremental"))
            remaining[e.seat-1] -= e.paid
            if e.street==event.street:
                commits[e.seat-1] = e.target
        else:
            kind = e.kind.lower()
            actions.append(dict(a,kind=kind))
        route.append(dict(a,kind=kind,pot_before=e.pot,sequence=i,evidence=f"{i}:{i}:synthetic"))
    digest = sha256(repr((v,result.stacks,actions,sorted(holders or ()))).encode()).hexdigest()
    common = dict(hand_id="synthetic-"+digest[:16],table_id="offline117")
    state = dict(common,revision=1,status="ready",dealer=v.button,street=v.street,
                 hero_to_act=True,actor=seat,hero_cards=list(v.hand),visible_cards=list(v.board),
                 pot=event.pot,contributions=commits,seats=[True]*9,stacks=remaining)
    if holders is not None:
        state.update(squid_remaining=8-len(holders),
                     squid_owners=["present" if s in holders else "absent" for s in SEATS])
    profile = dict(status="VERIFIED",source="synthetic",short_open_rule="FULL_INCREMENT",
                   variant=f"NLHE_{d.ante}_{d.bb}_{d.ante}_CUMULATIVE",fold_without_wager=False,
                   clockwise_dealt_seats=list(CLOCKWISE_SEATS))
    replay = dict(common,state_version=1,data_class="DEMO",rules_status="VERIFIED",
                  game="classic-squid" if holders is not None else "standard",game_type="NLHE",
                  blinds=[d.ante,d.bb],ante=d.ante,hero_seat=seat,source_sha256=digest,frame=index+1,
                  timestamp="2026-01-01T00:00:00+00:00",small_blind=d.sb_seat,big_blind=d.bb_seat,
                  position=v.position,panel_route=route,actions=actions,legal_rule_profile=profile,
                  event_ids=[f"{digest}-{i}" for i in range(index)],
                  stacks={str(s):result.stacks[s] for s in SEATS})
    return dict(input_snapshot=dict(state=state,replay=replay))


def _check(d,result,index,holders):
    from .base73 import run
    from .verify81 import verify
    record = snapshot(d,result,index,holders)
    event = result.events[index]
    # Only a closing river price can take the exact route. Bound any fallback
    # to the same pilot size and use its own scheduled critical value below.
    exact_candidate = event.street=="river" and event.due and event.minimum is None
    options = dict(refine=True,adaptive_cap=400) if exact_candidate else dict(refine=False,sampling_risk=True)
    q = run(record,seed=117,samples=400,**options)
    audit = verify(q,require_baseline=True,snapshot=record["input_snapshot"])
    report = dict(seed=d.seed,hand=d.hand,index=index,seat=event.seat,verification=audit["status"],
                  samples=q.get("samples",0),engine_seed=117,input_sha256=q["baseline"].get("input_sha256"))
    if audit["status"]!="verified":
        return dict(report,status="unverified",reason=audit["reason"])
    alternative = _alternative(event)
    if alternative is None:
        return dict(report,status="no_alternative")
    def locate(kind,target):
        # The solver collapses ALL_IN and CALL when both close at one price.
        if kind=="ALL_IN" and event.due and target<=event.high:
            kind="CALL"
        for i,r in enumerate(q["actions"]):
            if r["action"]==kind and (kind=="FOLD" or r["target"]==target):
                return i
    a = locate(event.kind,event.target)
    b = locate(*alternative)
    report["candidates"] = [[r["action"],r["target"],r["total_ev"]/d.bb] for r in q["actions"]]
    if a is None or b is None:
        return dict(report,status="outside_action_grid")
    delta = (q["actions"][a]["total_ev"]-q["actions"][b]["total_ev"])/d.bb
    if q["baseline"]["method"]=="conditional_enumeration":
        return dict(report,status="enumerated",delta_bb=delta,interval_bb=None,
                    enumerated_combos=q["enumeration"]["enumerated_combos"],
                    supports_loss=delta < -1e-8)
    from .offline_review.stability110 import analyze as stability
    # Stale or missing contrasts cannot imply a confirmed loss. Use the same
    # raw-plan mapping, adaptive critical value and consistency checks as V110.
    free = q.get("future72",{}).get("check_comparison",{}).get("selected")=="no_invest"
    rows = [dict(r,plan="CHECK_FREE" if free and r["action"]=="CHECK" else r["action"])
            for r in q["actions"]]
    sample = stability(q,rows,a,None)["sampling"]
    comparisons = [p for p in sample.get("comparisons",()) if p["rival"]==b]
    if (len(comparisons)!=1 or not isclose(comparisons[0]["delta"],-delta*d.bb,
                                           abs_tol=1e-6,rel_tol=1e-10)):
        return dict(report,status="pair_unavailable",reason=sample["status"])
    pair = comparisons[0]
    interval = [-pair["high"]/d.bb,-pair["low"]/d.bb] if pair["se"] else None
    return dict(report,status="matched",delta_bb=delta,groups=sample["groups"],
                interval_bb=interval,supports_loss=bool(interval and interval[1]<0))


def _group(axis,value,stats):
    # Cluster sandwich for the ratio sum(delta)/sum(decisions). All seats and
    # hands from one seed are a single unit, including a truncated squid round.
    k,n,total,yy,yn,nn,worst = stats
    mean = total/n
    residual = max(0.,yy-2*mean*yn+mean*mean*nn)
    se = sqrt(k/(k-1)*residual)/n if k>1 else None
    return dict(axis=axis,value=value,n=n,units=k,mean_bb=mean,se_bb=se,
                negative_without_worst_seed=k>1 and total-worst<0 and mean<0)


def analyze(report,*,top=10,crosscheck=2,seat=None):
    """Replay one prespecified or seed-selected seat per hand, all its actions."""
    if (type(top) is not int or top<1 or type(crosscheck) is not int or crosscheck<0
            or seat is not None and (type(seat) is not int or seat not in SEATS)):
        raise ValueError("Expected positive top, nonnegative checks and a valid seat")
    config = report["config"]
    if report["units"]!=config["hands"]:
        raise ValueError("Expected a complete batch report")
    groups = defaultdict(lambda:[0,0,0.,0.,0.,0.,0.])
    cluster = defaultdict(list)
    def flush():
        for key,values in cluster.items():
            n,y = len(values),sum(values)
            stats = groups[key]
            stats[6] = min(stats[6],y)
            for j,inc in enumerate((1,n,y,y*y,n*y,n*n)):
                stats[j] += inc
        cluster.clear()
    previous = None
    hands = decisions = 0
    examples = []
    for d,result,styles in batch115.replay(report):
        if d.seed!=previous:
            flush()
            holders = frozenset() if config["squid"] else None
            previous = d.seed
        hands += 1
        s = seat or 1+int.from_bytes(sha256(f"seat117/{d.seed}/{d.hand}".encode()).digest(),"big")%9
        style = styles[s-1]
        name = style if isinstance(style,str) else style["style"]
        policy = build_policy(styles,seed=d.seed,hand=d.hand,holders=holders)
        for i,event in enumerate(result.events):
            if event.seat!=s:
                continue
            move = _alternative(event)
            if move is None:
                continue
            chips,squid = _contrast(d,result,policy,i,move,holders)
            delta = chips+squid
            decisions += 1
            features = dict(position=event.position,street=event.street,hand_class=hand_class(d.holes[s-1]),
                            action=event.kind,pressure=_pressure(event),style=name)
            for key in features.items():
                cluster[key].append(delta)
            cluster["contrast",event.kind+" vs "+move[0]].append(delta)
            if delta<0:
                item = dict(features,seed=d.seed,hand=d.hand,button=d.button,seat=s,index=i,
                            kind=event.kind,target=event.target,alternative=list(move),
                            chips_bb=chips,squid_bb=squid,delta_bb=delta)
                heapq.heappush(examples,(-delta,decisions,item,d,result,holders))
                if len(examples)>top:
                    heapq.heappop(examples)
        holders = _owners(holders,result)
    flush()
    if hands!=report["hands"]:
        raise ArithmeticError("Replayed hand count differs from batch")
    rows = sorted((_group(*k,v) for k,v in groups.items()),key=lambda r:(not r["negative_without_worst_seed"],r["mean_bb"]))
    bad,checks = [],[]
    for _,_,item,d,result,holders in sorted(examples,reverse=True):
        bad.append(item)
        if len(checks)<crosscheck:
            try:
                checks.append(_check(d,result,item["index"],holders))
            except (ValueError,ArithmeticError) as err:
                checks.append(dict(status="unverified",reason=str(err),seed=d.seed,hand=d.hand,
                                   seat=item["seat"],index=item["index"]))
    return dict(hands=hands,decisions=decisions,seat=seat,config=config,groups=rows,
                bad_examples=bad,checks=checks,units=report["units"],incomplete=report["incomplete"],
                method="one_decision_common_random_numbers",
                scope="Actual minus alternative BB. Equal-rate continuation for squid. "
                      "Exploratory groups overlap; extreme examples selected after play. "
                      "Model intervals exclude range uncertainty and selection across hands.")
