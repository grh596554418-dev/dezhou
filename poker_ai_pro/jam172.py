"""Recover synthetic ranges from the public action prefix only.

This module knows the bot population, never the seat's chosen style or the
actual deal. A style is persistent, so marginalize AFTER multiplying its
action probabilities, including the observed size when it was a raise.
"""
from collections import Counter
from functools import lru_cache
from itertools import accumulate
from math import exp
from types import SimpleNamespace

from .bots113 import _score, STYLES, TIGHT
from .offline_review.ranges import BOARD_COUNT


@lru_cache(maxsize=32768)
def score(hand, board, depth):
    return _score(SimpleNamespace(hand=hand, board=board, stack=depth, bb=1))


def _keep(value, threshold, cfg, incentive):
    if value >= .92:
        return 1.
    return 1 / (1 + exp((threshold + cfg["tightness"] - incentive - value)/.061))


def _threshold(pre, position, raises, due, pot):
    return ((.46 + TIGHT.get(position, 0.) if pre else .335)
            + .045*min(raises,4) + .42*due/(pot+due))


def _event(action, context, board, position, missing):
    """Only action-time stack, price and board are visible at each step."""
    prefix = board[:BOARD_COUNT[action.street]]
    pre = not prefix
    due, call, stack = context["due"], context["call"], context["stack"]
    bb, raises, minimum = context["bb"], context["raises"], context["minimum"]
    pot = action.pot_before
    # Engine121 always records incremental chip debits.
    target = call - due + (action.amount or 0)
    ceiling = call - due + stack
    aggressive = action.kind in ("raise","bet")
    threshold = _threshold(pre,position,raises,due,pot)
    def likelihood(value, cfg):
        incentive = cfg["pursuit"] * (1.5/missing) if missing else 0.
        keep = _keep(value,threshold,cfg,incentive) if due else 1.
        if minimum is None:
            return 0. if aggressive else keep
        bluff = cfg["bluff"]/(1+raises) if value < .59 else 0.
        trap = cfg["trap"] if value >= .79 else 0.
        edge = value + incentive - .045*raises
        shove = pre and stack <= cfg["shove_bb"]*bb and edge > .59
        frequency = 1. if shove else cfg["aggression"]*max(.04,min(1.,(edge-.37)*3.2))
        if not aggressive:
            return (1-bluff)*keep*(trap + (1-trap)*(1-frequency))
        amount = ceiling if shove else min(ceiling, max(minimum,call+round(cfg["size"]*(pot+due))))
        if amount != target:
            return 0.
        return (1-trap)*(bluff+(1-bluff)*keep*frequency)

    cache = {}
    def factors(hand):
        value = score(hand,prefix,0 if prefix else stack/bb)
        if value not in cache:
            cache[value] = tuple(likelihood(value,c) for c in STYLES.values())
        return cache[value]
    return factors


def infer(seat, position, missing, board, route, contexts, combos):
    factors = [_event(a,contexts[i],board,position,missing)
               for i,a in enumerate(route) if a.seat == seat]
    if not factors:
        return None
    styles = {}
    mass = []
    for hand in combos:
        values = factors[0](hand)
        for event in factors[1:]:
            values = tuple(x*y for x,y in zip(values,event(hand)))
        styles[hand] = values
        mass.append(sum(values))
    largest = max(mass)
    if largest <= 0:
        # A custom player can produce a size no configured bot ever uses.
        return None
    # Integer tickets preserve physical-combo order for the joint blocker sampler.
    tickets = [max(1,round(p/largest*(1<<40))) if p else 0 for p in mass]
    return tickets, styles


def apply(dynamic, positions, board, route, options, combos, scores, distribution, audit):
    contexts = {**options["preflop"], **options["postflop"]}
    posterior = {}
    for seat in distribution:
        missing = 0 if seat in dynamic.holders else dynamic.missing
        update = infer(seat,positions[seat],missing,board,route,contexts,combos)
        if update is None:
            audit[seat]["jam172"] = dict(model="unchanged",reason=(
                "unsupported_prefix" if any(a.seat == seat for a in route) else "no_actions"))
            continue
        tickets, posterior[seat] = update
        distribution[seat] = tuple(accumulate(tickets))
        tiers = Counter()
        for hand, n in zip(combos,tickets):
            tiers[scores[hand]] += n
        total = sum(tickets)
        entry = audit[seat]
        entry["jam172"] = dict(model="public_style_mixture", events=len(entry["route"]),
            route_role="generic_reference_only", reference_mass=entry["updated_mass"],
            support=sum(bool(t) for t in tickets), effective_combos=total**2/sum(t*t for t in tickets))
        entry["updated_mass"] = {tier:n/total for tier,n in tiers.items()}
    return posterior


def probability(weights, hand, board, stack, bb, position, due, pot, raises, missing):
    value = score(hand,board,0 if board else stack/bb)
    threshold = _threshold(not board,position,raises,due,pot)
    bonus = 1.5/missing if missing else 0.
    return sum(w*_keep(value,threshold,c,bonus*c["pursuit"])
               for w,c in zip(weights,STYLES.values()) if w) / sum(weights)
