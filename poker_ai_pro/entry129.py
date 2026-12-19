"""First-in and facing-raise voluntary entry review, split by position and class."""
from collections import Counter, defaultdict

from .counter126 import evaluate, moves
from .engine121 import expand_root
from .jam127 import collect
from .pf_ranges import hand_class
from .quality125 import spots
from .table111 import SEATS


def select_size(config):
    return config.get("preflop","baseline")


def aggressive(s):
    return s["actual"][0] in ("RAISE","BET","ALL_IN") and s["actual"][1]>high(s)


def high(s):
    blind = s["bb"] if s["street"]=="preflop" else 0
    return max([blind]+[e["target"] for e in s["history"] if e["street"]==s["street"]])


def _extra(s):
    # On a live decision, prior complete streets cannot have unmatched
    # returns. Reconstruct street commitments and behind exclusively from
    # forced bets plus observed debits, never from terminal net stacks.
    from .seat_rules import blind_seats
    row = s["row"]
    minimum = row["minimum"]
    if minimum is None or minimum>=row["ceiling"]:
        return []
    hero,bb = s["seat"],s["bb"]
    sb,big = blind_seats(s["button"],SEATS)
    paid = dict.fromkeys(SEATS,0)
    paid[sb],paid[big] = bb//2,bb
    behind = {seat:s["stacks"][seat-1]-bb//2-paid[seat] for seat in SEATS}
    if s["street"]!="preflop":
        paid = dict.fromkeys(SEATS,0)
    live = set(SEATS)
    for e in s["history"]:
        seat=e["seat"]
        behind[seat]-=e["paid"]
        if e["street"]==s["street"]:
            paid[seat]+=e["paid"]
        if e["kind"]=="FOLD":
            live.remove(seat)
    current = high(s)
    rule = dict(min_amount=minimum,max_amount=row["ceiling"],step=1)
    initial = dict(high=current,committed=paid,remaining=behind,active=live)
    plan = dict(targets=[n for k,n in moves(s) if k in ("BET","RAISE")])
    for recipe in ("narrow","wide"):
        check = expand_root(plan,rule,initial,hero,row["pot"],recipe)["sizing121"]
        yield check


def compare(s,draws,seed):
    candidates = moves(s)
    sizes = list(_extra(s))
    for row in sizes:
        if row["added"] is not None:
            candidates.append(("RAISE" if high(s) else "BET",row["added"]))
    result = evaluate(s,draws=draws,seed=seed,candidates=candidates)
    return dict(ess=result["ess"],sizes=sizes,rows=result["rows"],best=result["best"])


def _first(s):
    return s["street"]=="preflop" and not any(e["seat"]==s["seat"] for e in s["history"])


def analyze(report,*,draws=32,limit=3,seed=126):
    groups = defaultdict(Counter)
    for s in spots(report):
        if _first(s):
            key = (s["position"],hand_class(s["hero_cards"]),high(s)>s["bb"])
            g = groups[key]
            g["opportunities"]+=1
            g["entered"]+=int(s["actual"][0] not in ("FOLD","CHECK"))
            g["raised"]+=int(aggressive(s))
    def one(s):
        if _first(s):
            return dict(compare(s,draws,seed),hand_class=hand_class(s["hero_cards"]),
                        facing_raise=high(s)>s["bb"])
    table = [dict(position=p,hand_class=h,facing_raise=r,vpip=g["entered"]/g["opportunities"],
                  pfr=g["raised"]/g["opportunities"],**g) for (p,h,r),g in sorted(groups.items())]
    return collect(report,one,limit=limit,evidence=dict(axis="preflop",groups=table,draws=draws,
                   seed=seed,scope="First decisions only. Raises and voluntary chip entries exclude free checks. "
                   "Counterfactual EV is relative to the recorded move, in BB."))
