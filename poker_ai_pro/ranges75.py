"""Invert Base 1.0's preflop action prior at each observed decision.

An open or reraise is evidence of aggression. The prior has no distribution
over the raiser's chosen amount conditional on their cards. That amount
enters subsequent decisions as the price to which those players responded.
Independent historical size evidence, if validated, is applied separately.
"""
from fractions import Fraction

from . import prebase73
from .effective75 import contestable, facing_for
from .pf_ranges import hand_class
from .seat_rules import raise_increment, reopened


def preflop_contexts(bound, route, positions):
    """Replay a validated ledger from starting stacks. Never use later actions,
    final active seats, end-of-street stacks or any community cards as inputs.
    """
    bb = bound.ledger.big_blind
    stacks = dict(bound.snapshot.starting_stacks)
    unknown_depth = {int(s) for s,p in bound.provenance.get("folded217",{}).items() if not p["exact"]}
    active = set(stacks)
    capacity = stacks.copy()
    pending = active.copy()
    paid = dict.fromkeys(active, 0)
    acted = {}
    ante = high = raises = callers = index = 0
    increment = bb
    facing = before = None
    contexts = {}
    for entry in bound.ledger.entries:
        if entry.street != "preflop" or entry.kind == "refund":
            break
        seat = entry.seat
        if entry.kind in ("ante", "blind"):
            stacks[seat] -= entry.amount
            if entry.kind == "ante":
                ante += entry.amount
                capacity[seat] -= entry.amount
            else:
                paid[seat] += entry.amount
                high = max(high, paid[seat])
            continue

        if index >= len(route):
            raise ValueError("Missing preflop action evidence")
        action = route[index]
        target = paid[seat] + entry.amount
        kind = entry.kind
        if kind == "wager":
            kind = "raise" if target > high else "call"
        expected_amount = target if entry.semantics == "raise_to" else entry.amount
        if (action.kind != kind or action.seat != seat or action.street != "preflop"
                or action.amount is not None and action.amount != expected_amount
                or action.pot_before is not None and action.pot_before != ante + sum(paid.values())):
            raise ValueError("Preflop evidence disagrees with the ledger")

        if kind == "fold":
            active.remove(seat)
        else:
            others = {s for s in active if s != seat and stacks[s]}
            ceiling = paid[seat] + stacks[seat]
            due = min(high, ceiling) - paid[seat]
            minimum = None
            if others and ceiling > high and reopened(seat, acted, high, increment):
                minimum = min(high + increment, ceiling)
            price = facing_for(facing, high, ceiling, before, ceiling)
            if price:
                price = (price[0], price[1] + ante, price[2])
            contexts[index] = dict(
                position=positions[seat], bb=bb, stack=stacks[seat], due=due,
                call=paid[seat] + due, minimum=minimum, active=len(active),
                callers=callers, raises=raises, facing=price,
                total=ante + contestable(paid, ceiling), last=not (pending & others),
                all_in=bool(price and (not stacks[price[2]] or due == stacks[seat])))
            # Only seats still live at this action can supply implied odds.
            # A ledger-only positive remainder cannot cap historical implied
            # odds. If a known player already covers this actor the cap is
            # determined regardless. Otherwise use the uncapped prior and
            # omit the unobservable effective sizing band.
            known = active - unknown_depth
            uncertain = seat in unknown_depth or (
                bool(others & unknown_depth)
                and not any(capacity[s] >= ceiling for s in others - unknown_depth))
            if not uncertain:
                available = prebase73.matched_stack(seat, known, capacity, paid[seat])
                if available != stacks[seat]:
                    contexts[index]["matchable"] = available

            if target > high:
                from .sizing76 import size_context
                if not uncertain:
                    limit = min(ceiling, max(paid[s]+stacks[s] for s in others - unknown_depth))
                    contexts[index]["sizing76"] = size_context(
                        target, high, limit, ante + sum(paid.values()), bb, raises,
                        positions[seat], len(active), minimum=minimum)
                before = paid.copy()
                facing = (target - high, sum(paid.values()), seat)
                increment = raise_increment(high, target, increment, ceiling)
                high = target
                raises += 1
                callers = 0
                pending.update(others)
            elif due:
                callers += 1
            paid[seat] = target
            stacks[seat] -= entry.amount
            acted[seat] = high
        pending.discard(seat)
        index += 1
    if any(a.street == "preflop" for a in route[index:]):
        raise ValueError("Unexpected preflop action beyond the ledger")
    return contexts


def action_likelihood(kind, context):
    """Cache the common probability for each class, preserving combo counts."""
    if "sizing76" in context:
        context = {k: v for k, v in context.items() if k != "sizing76"}
    aggressive = kind == "raise"
    cache = {}
    if not context["due"]:
        # Free big-blind option after limpers uses plan(), as in the rollout.
        option = context.copy()
        committed = option.pop("call")
        option.pop("due")
        option.update(high=committed, committed=committed, pot=option.pop("total"),
                      maximum=committed + option["stack"])

    def probability(cards):
        name = hand_class(cards)
        if name not in cache:
            if context["due"]:
                _, mass, _ = prebase73.prior(cards, **context)
                value = mass[2 if aggressive else 1]
            else:
                plan = prebase73.plan(cards, **option)
                value = plan["mass"]["raise" if aggressive else "passive"]
            cache[name] = Fraction(value)
        return cache[name]
    return probability
