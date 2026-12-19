"""Preflop training response prior, before history. A heuristic, not solver equity."""
from .response55 import probabilities


def prior(hand, *, position, due, call, minimum, active, callers, raises,
          facing, total, stack, last, bb, all_in):
    """Return regime, fold/call/raise mass and optional legal increase target.

    total is the live pot contestable by the respondent including antes, before
    calling. facing[1] is the pot including antes *before* the last increase.
    The deep label is kept compatible with the historical response guard.
    The legal minimum determines reopening, even against an all-in multiway.
    """
    if due <= 0:
        raise ValueError("Only for facing a wager")
    pay = min(due, stack)
    previous = facing[1] if facing else total
    deep = all_in and pay >= 40 * bb and pay >= 2 * max(bb, previous)
    kind = "deep_all_in" if deep else "reraise" if raises > 1 else "first"
    dist = probabilities((), hand, position, due, call, minimum, active,
                         callers, raises, facing, total, stack, last, bb)
    fold = dist.get(("FOLD", 0), 0.)
    passive = dist.get(("CALL", call), 0.)
    target = minimum
    aggression = 0.
    for (action, size), mass in dist.items():
        if action in ("RAISE", "ALL_IN"):
            target, aggression = size, mass
    return kind, (fold, passive, aggression), target
