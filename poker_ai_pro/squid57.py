"""Offline continuation of a nine-seat squid round, conditional on completion."""
from fractions import Fraction
from functools import lru_cache
from math import isfinite

from .g54.poker_math.squid_round import SEATS, SquidRound


def _next(missing, weights):
    if len(missing) == 1:
        return {}
    total = sum(weights[s - 1] for s in missing)
    return {s: weights[s - 1] / total for s in sorted(missing)}


@lru_cache(maxsize=4096)
def _last(missing, weights):
    """Distribution of the last seat left, in seat order. Exact subset DP."""
    if len(missing) == 1:
        return tuple(int(s in missing) for s in range(1, 10))
    result = [0] * 9
    for winner, prob in _next(missing, weights).items():
        child = _last(missing - {winner}, weights)
        for seat in missing - {winner}:
            result[seat - 1] += prob * child[seat - 1]
    return tuple(result)


def forecast(state, weights=None):
    """Return conditional next award, future acquisition, payer risk and net transfer.

    Fixed positive propensities are normalized over non-holders after each
    award. Split pots and wins by holders are self-loops: conditioning on the
    next new award sums out arbitrarily many unchanged hands. This assumes
    eventual settlement, with no timeout or player turnover. Existing holders
    have zero probability of a *new* acquisition.
    """
    if not isinstance(state, SquidRound):
        raise ValueError("Expected a verified nine-seat SquidRound")
    if weights is None:
        weights = [1] * 9
    if (not isinstance(weights, (list, tuple)) or len(weights) != 9
            or any(type(w) not in (int, float) or w <= 0
                   or (type(w) is float and not isfinite(w)) for w in weights)):
        raise ValueError("Expected nine positive finite propensities in seat order")
    weights = tuple(Fraction(str(w)) for w in weights)
    missing = SEATS - state.holders
    next_award = _next(missing, weights)
    payer = dict(enumerate(_last(missing, weights), 1))
    transfer = state.expected_transfers(
        None if state.complete else {s: payer[s] for s in missing})
    if sum(payer.values()) != 1 or sum(transfer.values()) != 0:
        raise ArithmeticError("Inconsistent squid settlement")
    return dict(
        next_award={s: float(next_award.get(s, 0)) for s in payer},
        acquire={s: float(1 - p) if s in missing else 0. for s, p in payer.items()},
        payer={s: float(p) for s, p in payer.items()},
        transfer={s: float(v) for s, v in transfer.items()},
    )
