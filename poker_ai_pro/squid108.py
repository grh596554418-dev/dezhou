"""Classic squid, conditional on completion with fixed participants and rates.

Use the same latent future award order for each current action. Independent
exponential clocks with positive rates generate Plackett-Luce orders. Deleting
the current recipient leaves the correct order distribution on the survivors.
Only the final two clocks can therefore affect who pays.
"""
from itertools import permutations
from math import fsum, log, log1p, sqrt
from random import Random

from .g54.poker_math.squid_round import SEATS, SquidRound
from .squid99 import project


def _shares(seats, rates):
    scale = max(rates[s-1] for s in seats)
    weights = [rates[s-1]/scale for s in seats]
    total = fsum(weights)
    return [(s,w/total) for s,w in zip(seats,weights)]


def _pairs(missing, rates):
    """Forward probability flow to the ordered (penultimate, last) seats."""
    levels = {tuple(sorted(missing)): 1.}
    for _ in range(len(missing)-2):
        children = {}
        for seats,mass in levels.items():
            for s,p in _shares(seats,rates):
                key = tuple(i for i in seats if i != s)
                children[key] = children.get(key,0.) + mass*p
        levels = children
    for seats,mass in levels.items():
        for seat,p in _shares(seats,rates):
            yield seat, sum(seats)-seat, mass*p


def continuation(state, awards, rates):
    """Separate last-place loss from receipt. Cross-check the subset DP."""
    check = project(state,awards,rates)
    missing = SEATS-state.holders
    payer = [0.]*9
    for second,last,mass in _pairs(missing,rates):
        removed = awards.get(last,0.)
        payer[last-1] += mass*(1.-removed)
        payer[second-1] += mass*removed
    payment = state.payment_per_winner
    losses = [8*payment*p for p in payer]
    receipts = [payment*(1.-p) for p in payer]
    net = [a-b for a,b in zip(receipts,losses)]
    if (abs(fsum(net))>1e-8 or abs(fsum(payer)-1)>1e-12
            or any(abs(x-y)>1e-8 for x,y in zip(check["transfer"],net))):
        raise ArithmeticError("Final-pair continuation differs from the settlement DP")
    return dict(payer=payer,loss=losses,receipt=receipts,transfer=net)


def simulate(state, awards, rates, *, rounds=10000, seed=108):
    """Offline validation only. Skip unchanged hands and simulate to payout."""
    if type(rounds) is not int or rounds<1 or type(seed) is not int:
        raise ValueError("Expected a positive sample count and integer seed")
    expected = continuation(state,awards,rates)
    rng = Random(seed)
    choices = [(s,p) for s,p in awards.items() if p]
    losses = [0]*9
    for _ in range(rounds):
        draw = rng.random()
        for winner,p in choices:
            draw -= p
            if draw<0:
                break
        current = state.after_hand(winner)
        def clock(s):
            u = rng.random()
            return log(-log1p(-u))-log(rates[s-1]) if u else float("-inf")
        order = sorted(sorted(SEATS-current.holders), key=clock)
        for s in order[:-1]:
            current = current.after_hand(s)
        net = current.transfers
        if sum(net.values()) or net[order[-1]] != -8*state.payment_per_winner:
            raise ArithmeticError("Unbalanced simulated payment")
        losses[order[-1]-1] += 1
    risk = [n/rounds for n in losses]
    return dict(rounds=rounds, seed=seed, expected=expected, payer=risk,
                transfer=[state.payment_per_winner*(1-9*p) for p in risk],
                payer_se=[sqrt(p*(1-p)/rounds) for p in expected["payer"]])


def bounds(state, hero, rows, ref, details):
    """Sharp bounds over all fixed positive future rates, common to actions.

    Every pair order can be approached by making its two rates successively
    smaller than the rest. Regret is a maximum of pairwise EV differences.
    Take differences *within* each order before maximizing, never across two
    inconsistent worlds. Equal-rate averages must reproduce the actual EV.
    """
    if (not isinstance(state,SquidRound) or state.complete or type(hero) is not int
            or hero not in SEATS or not rows or len(rows)!=len(details)):
        raise ValueError("Expected an open squid round with aligned actions")
    missing = sorted(SEATS-state.holders)
    swing = 9*state.payment_per_winner
    scenarios = []
    for second,last in permutations(missing,2):
        def risk(point):
            p = point["award"][last-1]
            return 1.-p if hero==last else p if hero==second else 0.
        base = risk(ref)
        values = [r["chip_ev"]+swing*(base-risk(point))
                  for r,point in zip(rows,details)]
        scenarios.append((max(values),values))
    report = []
    for i,row in enumerate(rows):
        ev = [values[i] for _,values in scenarios]
        if not abs(fsum(ev)/len(ev)-row["total_ev"])<=1e-6:
            raise ArithmeticError("Equal-rate order average does not match current EV")
        regret = max(best-values[i] for best,values in scenarios)
        report.append(dict(total_range=[min(ev),max(ev)],max_regret=regret))
    return dict(method="fixed_rate_final_pair",calibrated=False,used_for_policy=False,
                assumption="Fixed current hand outcomes and common positive rates until payout",
                pairs=len(scenarios),rows=report,
                stable_leaders=[i for i,r in enumerate(report) if r["max_regret"]<=1e-8])
