"""Offline paired policy rollouts from a decision View, independent of the recorded runout."""
from bisect import bisect_right
from collections import Counter
from itertools import accumulate, combinations
from math import fsum, sqrt
from random import Random
from statistics import NormalDist
from types import SimpleNamespace

from . import (base73, batch115 as batch, bots113, dynamic167, dynamic_ev165, engine121,
               hand112, range94, ranges75, ranges78, table111)
from .g54.p1_engine import bind_input
from .g54.poker_math.cards import DECK
from .g54.state import TableState
from .g54_conditioning import adjusted_weights, as_route
from .seat_rules import positions_by_seat


PERCENT = (25,33,50,75,100,150)
RESPONSES = ("fold","call","raise","no_response")


def candidates(v,move):
    choices,skipped = {},{}
    current = hand112._decision(v,move)
    def include(choice,label):
        # A short all-in call is one wager, even when both commands are accepted.
        if choice[0] in ("ALL_IN","CALL") and v.ceiling<=v.high:
            choice = current if current[0] in ("ALL_IN","CALL") else ("CALL",v.call)
        choices.setdefault(hand112._decision(v,choice),[]).append(label)
    include(current,"current")
    if v.due:
        include(("FOLD",0),"fold")
        include(("CALL",v.call),"call")
    else:
        include(("CHECK",v.call),"check")
    for pct in PERCENT:
        label = f"{pct}%"
        target = v.high+((v.pot+v.due)*pct+50)//100
        if v.minimum is None:
            skipped[label] = "no_raise_right"
        elif target<v.minimum:
            skipped[label] = "below_minimum"
        elif target>v.ceiling:
            skipped[label] = "above_stack"
        else:
            kind = "ALL_IN" if target==v.ceiling else "RAISE" if v.high else "BET"
            include((kind,target),label)
    if v.minimum is not None or v.ceiling<=v.high:
        include(("ALL_IN",v.ceiling),"all_in")
    else:
        skipped["all_in"] = "no_raise_right"
    return choices,skipped


def _ranges(v,payload,guard):
    fields = dict(payload["state"])
    for key in ("visible_cards","hero_cards","seats","stacks","contributions","squid_owners"):
        if key in fields:
            fields[key] = tuple(fields[key])
    state,replay = TableState(**fields),payload["replay"]
    bound = bind_input(state,replay)
    route = as_route(replay["panel_route"],v.street,replay["frame"])
    if len(route)!=len(v.history):
        raise ValueError("Incomplete public prefix")
    order = replay["legal_rule_profile"]["clockwise_dealt_seats"]
    positions = range94.positions_for_history(v.button,order)
    context = dict(preflop=ranges75.preflop_contexts(bound,route,positions),
                   postflop=ranges78.postflop_contexts(bound,route,positions_by_seat(v.button,order,ring=order)))
    deck = tuple(c for c in DECK if c not in v.hand and c not in v.board)
    if v.board:
        context["prefix_support"] = dict.fromkeys(combinations([c for c in DECK if c not in v.hand],2),1.)
    prior = dict.fromkeys(combinations(deck,2),1.)
    ranges = {}
    for seat in v.active:
        if seat==v.seat:
            continue
        guard()
        weights,_ = adjusted_weights(prior,v.board,seat,positions,route,{},(False,True),v.bb,guard,**context)
        ranges[seat] = tuple(weights),tuple(accumulate(map(float,weights.values())))
    return state,ranges,deck


def _sample(v,ranges,deck,rng,prototype,seats):
    # Reject the whole vector on collision. Sequentially redrawing one seat would
    # bias that seat's peers. Folded cards are marginalized as uninformative.
    for _ in range(20000):
        used = set()
        holes = [None]*9
        holes[v.seat-1] = v.hand
        for seat,(hands,cumulative) in ranges.items():
            a,b = hands[bisect_right(cumulative,rng.random()*cumulative[-1],0,len(hands)-1)]
            if a in used or b in used:
                break
            used.update((a,b))
            holes[seat-1] = (a,b)
        else:
            break
    else:
        raise ArithmeticError("Could not draw a legal joint range")
    cards = [c for c in deck if c not in used]
    rng.shuffle(cards)
    for s in seats:
        if holes[s-1] is None:
            holes[s-1] = (cards.pop(),cards.pop())
    board = v.board+tuple(cards[:5-len(v.board)])
    return SimpleNamespace(**prototype,holes=tuple(holes),board=board)


def _response(events,index,hero):
    # Only a direct priced response to this particular increase qualifies.
    root = events[index]
    if root.target<=root.high or index+1>=len(events):
        return "no_response"
    e = events[index+1]
    if e.seat==hero or e.street!=root.street or e.due<=0:
        return "no_response"
    return "fold" if e.kind=="FOLD" else "raise" if e.target>e.high else "call"


def _branch(v,deal,policy,seats,stacks,choice,fish):
    index = len(v.history)
    def choose(w):
        i = len(w.history)
        if i<index:
            e = v.history[i]
            if e.seat!=w.seat or e.street!=w.street:
                raise ValueError("Action order differs from prefix")
            return e.kind,e.target
        if i==index:
            if w!=v:
                raise ValueError("Decision differs from replayed prefix")
            return choice
        return policy(w)
    result = hand112._play(deal,choose,seats,stacks)
    if len(result.events)<=index or sum(result.net.values())!=-result.rake:
        raise ArithmeticError("Incomplete branch settlement")
    chips = result.net[v.seat]+stacks[v.seat]-v.stack
    bonus = 0. if fish is None else fish.bonus(result.main_winners,v.seat)-fish.value(v.seat,"none")
    return [chips,bonus,_response(result.events,index,v.seat)]


def _stats(choices,draws):
    n = len(draws)
    actions,values,pairs = [],[],[]
    def moments(xs):
        if min(xs)==max(xs):
            return xs[0],0.,0.
        mean = fsum(xs)/n
        sd = sqrt(fsum((x-mean)**2 for x in xs)/(n-1))
        return mean,sd,sd/sqrt(n)
    for i,((kind,target),labels) in enumerate(choices.items()):
        data = [r["outcomes"][i] for r in draws]
        chips,fish,responses = zip(*data)
        totals = [a+b for a,b in zip(chips,fish)]
        values.append(totals)
        total,sd,se = moments(totals)
        counts = Counter(responses)
        direct = n-counts["no_response"]
        actions.append(dict(action=kind,target=target,labels=labels,samples=n,effective_samples=n,
                            chip_ev=fsum(chips)/n,squid_ev=fsum(fish)/n,total_ev=total,sd=sd,se=se,
                            response_count=direct,no_response_count=n-direct,
                            conditional={k:counts[k]/direct for k in RESPONSES[:-1]} if direct else None,
                            **{k:counts[k]/n for k in RESPONSES}))
    critical = NormalDist().inv_cdf(1-.05/(4*max(1,len(actions)*(len(actions)-1)//2)))
    possible = set(range(len(actions)))
    for i,j in combinations(range(len(actions)),2):
        delta,sd,se = moments([a-b for a,b in zip(values[i],values[j])])
        low,high = delta-critical*se,delta+critical*se
        separated = n>=30 and sd>0 and (low>0 or high<0)
        if separated:
            possible.discard(j if low>0 else i)
        pairs.append(dict(i=i,j=j,delta=delta,se=se,sd=sd,low=low,high=high,separated=separated))
    winner = next(iter(possible)) if len(possible)==1 else None
    # Require direct support against every other action, not just transitive elimination.
    if any(winner in (p["i"],p["j"]) and not p["separated"] for p in pairs):
        winner = None
    return dict(actions=actions,pairs=pairs,critical=critical,samples=n,leader=winner,
                unresolved=sorted(possible))


def solve(view,holders,move,*,seed,samples=400,dynamic=None,should_stop=None):
    """Draw n and extend to 2n, sharing each hidden deal and seat-local random stream."""
    batch.integer("seed",seed,0)
    batch.integer("samples",samples,2,30000)
    def guard():
        if should_stop and should_stop():
            raise TimeoutError("Paused paired decision experiment")
    guard()
    v = view
    payload = engine121.snapshot(v,holders,dynamic=dynamic)["input_snapshot"]
    choices,skipped = candidates(v,move)
    state,ranges,deck = _ranges(v,payload,guard)
    replay = payload["replay"]
    stacks = {int(k):x for k,x in replay["stacks"].items()}
    seats = tuple(sorted(stacks))
    fish = None
    if dynamic is not None:
        fish,_ = dynamic_ev165.resolve(state,replay,seats,v.bb)
        if fish is None:
            raise ValueError("Invalid or unsettled dynamic roster")
    elif holders is not None:
        from .round162 import Round
        prior = Round([str(s) for s in seats],[str(s) for s in holders],bb=v.bb)
        fish = dynamic_ev165.Dynamic(prior,frozenset(seats),frozenset(holders))
    # Only forced amounts, positions and button are taken from this template.
    template = dynamic167._deal(0,stacks,v.button,v.bb)
    prototype = {k:x for k,x in vars(template).items() if k not in ("holes","board")}
    draws = []
    for number in range(1,2*samples+1):
        guard()
        rng = Random(f"deep255/{seed}/{number}")
        deal = _sample(v,ranges,deck,rng,prototype,seats)
        stream = rng.getrandbits(128)
        policy = bots113.make_bot("balanced",seed=stream,holders=fish.holders if fish else None,
                                  open_players=fish.missing if fish else None)
        outcomes = [_branch(v,deal,policy,seats,stacks,c,fish) for c in choices]
        draws.append(dict(id=number,weight=1,sha256=batch._digest([deal.holes,deal.board,stream]),
                          outcomes=outcomes))
    initial = _stats(choices,draws[:samples])
    final = _stats(choices,draws)
    final["doubled_leader"] = final["leader"]
    stable = final["leader"] is not None and final["leader"]==initial["leader"]
    if not stable:
        final["leader"] = None
    return dict(**final,initial=initial,stable=stable,initial_samples=samples,draws=draws,
                schema=255,seed=seed,move=list(move),input_sha256=base73.digest(payload),skipped=skipped,
                assumptions=dict(units="chips",chip_ev="incremental from decision, after simulated rake",
                  squid_ev="estimated change from pre-hand transfer expectation, not a realized payment",
                  squid_model="sole main winner, equal future acquisition rates, fixed lineup and absences",
                  distribution="public route likelihood, active ranges jointly conditioned on distinct cards",
                  continuation="balanced bots for all seats after intervention; common seat-local streams",
                  probabilities="first direct priced reply to hero increase; unconditional over draws",
                  conditional="over response_count only; null when none",
                  sizing="street high plus percent of gross pot after calling, rounded to nearest chip",
                  uncertainty="paired normal 95% Bonferroni over all pairs and both looks; excludes model bias",
                  minimum_separation_samples=30,zero_variance_separates=False,weighting="equal IID"))
