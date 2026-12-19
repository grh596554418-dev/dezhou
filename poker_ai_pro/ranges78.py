"""Causal postflop actions for the training range model."""
from math import isfinite

from .effective75 import contestable, facing_for
from .postprior70 import prior
from .seat_rules import raise_increment, reopened


def postflop_contexts(bound, route, positions):
    """Reconstruct each decision *before* paying its chips.

    The validated ledger supplies starting stacks and forced posts. No final
    active seats, current board, final pot or later-stack values enter here.
    Wagers carry across streets. Raise rights and street commitments reset.
    """
    bb = bound.ledger.big_blind
    stacks = dict(bound.snapshot.starting_stacks)
    active = set(stacks)
    wagers = dict.fromkeys(stacks, 0)
    street = None
    ante = index = 0
    contexts = {}
    for event in bound.ledger.entries:
        seat = event.seat
        if event.street != street:
            street = event.street
            paid = dict.fromkeys(stacks, 0)
            pending = active.copy()
            acted = {}
            high = callers = raises = 0
            increment = bb
            facing = before = None

        if event.kind in ("ante", "blind", "refund"):
            delta = -event.amount if event.kind == "refund" else event.amount
            stacks[seat] -= delta
            if event.kind == "ante":
                ante += delta
            else:
                wagers[seat] += delta
                paid[seat] += delta
                high = max(paid.values())
            continue
        if index >= len(route):
            raise ValueError("Missing action evidence in postflop reconstruction")
        action = route[index]
        target = paid[seat] + event.amount
        kind = event.kind
        if kind == "wager":
            kind = "call" if target <= high else "raise" if high else "bet"
        amount = target if event.semantics == "raise_to" else event.amount
        if (action.street != street or action.seat != seat or action.kind != kind
                or action.amount is not None and action.amount != amount
                or action.pot_before is not None and action.pot_before != ante + sum(wagers.values())):
            raise ValueError("Action evidence disagrees with the verified ledger")
        if seat not in active or stacks[seat] <= 0:
            raise ValueError("Cannot observe an action from an inactive seat")

        if kind == "fold":
            active.remove(seat)
        else:
            others = {s for s in active if s != seat and stacks[s] > 0}
            ceiling = paid[seat] + stacks[seat]
            if street != "preflop":
                cap = wagers[seat] + stacks[seat]
                call = min(high, ceiling)
                minimum = None
                if others and ceiling > high and reopened(seat, acted, high, increment):
                    minimum = min(high + increment, ceiling)
                price = facing_for(facing, high, ceiling, before, cap)
                if price is not None:
                    price = (price[0], price[1] + ante, price[2])
                contexts[index] = dict(
                    position=positions[seat], due=call-paid[seat], call=call,
                    minimum=minimum, active=len(active), callers=callers,
                    raises=raises, facing=price, total=ante+contestable(wagers, cap),
                    stack=stacks[seat], last=not (pending & others), bb=bb)
            if target > high:
                before = wagers.copy()
                facing = (target-high, sum(wagers.values()), seat)
                increment = raise_increment(high, target, increment, ceiling)
                high = target
                pending.update(others)
                raises += 1
                callers = 0
            elif kind == "call":
                callers += 1
            acted[seat] = high
            wagers[seat] += event.amount
            paid[seat] = target
            stacks[seat] -= event.amount
        pending.discard(seat)
        index += 1
    if index != len(route):
        raise ValueError("Unexpected action evidence beyond the ledger")
    return contexts


def action_likelihood(kind, context, board):
    """Use only this street's visible board and the respondent's own cards.

    The observed amount affects subsequent prices, not this action's mass.
    A tiny floor preserves legal holdings if a heuristic rounds to zero.
    """
    board = tuple(board)
    if len(board) not in (3, 4, 5) or kind not in ("bet", "raise", "call", "check"):
        raise ValueError("Expected a postflop action and its street board")
    if ((kind in ("raise", "call")) != (context["due"] > 0)
            or kind in ("bet", "raise") and context["minimum"] is None):
        raise ValueError("Observed postflop action is unavailable")
    index = 2 if kind in ("bet", "raise") else 1

    def probability(cards):
        mass, _ = prior(board, cards, **context)
        value = mass[index]
        if not isfinite(value) or not 0 <= value <= 1:
            raise ArithmeticError("Invalid conditional action probability")
        return max(1e-12, value)
    return probability
