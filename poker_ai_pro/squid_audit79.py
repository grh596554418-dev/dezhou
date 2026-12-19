"""Independent all-seat settlement checks for a conditional main-pot outcome.

Seat vectors are in 1..9 order. A folded nonholder remains eligible to pay
at the end of the round. Hypothetical acquisition speeds affect only future
awards, never the distribution already observed or sampled for this hand.
"""
from functools import lru_cache
from math import fsum, isfinite, prod

from .g54.poker_math.squid_round import SEATS, SquidRound
from .squid57 import forecast


SPEEDS = (1., .5, 2.)
ORDER = tuple(sorted(SEATS))


def _equal(state, hero, awards, speed):
    """When only hero's rate differs, all remaining peers are exchangeable."""
    risk = [0.] * len(SEATS)
    missing = SEATS - state.holders
    for winner, probability in awards.items():
        if not probability:
            continue
        remaining = missing - {winner}
        n = len(remaining)
        if speed == 1. or hero not in remaining:
            for seat in remaining:
                risk[seat-1] += probability / n
            continue
        # With j other nonholders the next acquisition must go to one of
        # them, repeatedly, for hero to be the final payer.
        own = prod(j/(j + speed) for j in range(1, n))
        others = n - 1
        peer = (1.-own)/others if others else 0.
        for seat in remaining:
            risk[seat-1] += probability * (own if seat == hero else peer)
    return risk


@lru_cache(maxsize=512)
def _weighted_risk(state, weights):
    # Cache only immutable continuation vectors, independent of this hand's
    # menu, action probabilities and strategic recommendation.
    result = forecast(state, weights)
    return tuple(result["payer"][s] for s in ORDER)


def _weighted(state, hero, awards, weights, speed):
    rates = list(weights)
    if hero not in state.holders and not state.complete:
        rates[hero-1] *= speed
    risk = [0.] * len(SEATS)
    for winner, probability in awards.items():
        if not probability:
            continue
        child = state.after_hand(winner) if winner is not None else state
        selected = weights if winner == hero or child.complete else rates
        for idx, p in enumerate(_weighted_risk(child, tuple(selected))):
            risk[idx] += probability * p
    return risk


def audit_round(state, hero, awards, *, weights=None):
    """Return absolute payment risks and net transfers, not chip EV deltas.

    awards maps a new holder to its probability on this hand. None covers
    ties and wins by current holders. Zero-probability seats may be omitted.
    Nonuniform weights are explicit scenario inputs, never learned defaults.
    """
    if (not isinstance(state, SquidRound) or state.big_blind not in (4, 6)
            or type(hero) is not int or hero not in SEATS or not isinstance(awards, dict)):
        raise ValueError("Invalid squid audit input")
    for seat, probability in awards.items():
        if (seat is not None and (type(seat) is not int or seat not in SEATS)
                or type(probability) not in (int, float) or not 0 <= probability <= 1
                or seat is not None and probability and (seat in state.holders or state.complete)):
            raise ValueError("Invalid main-pot award")
    if abs(fsum(awards.values()) - 1) > 1e-12:
        raise ValueError("Award probabilities must sum to one")
    if weights is not None:
        if (not isinstance(weights, (tuple, list)) or len(weights) != len(SEATS)
                or any(type(w) not in (int, float) or w <= 0 or not isfinite(w) for w in weights)):
            raise ValueError("Expected nine positive acquisition weights")
        if len({weights[i-1] for i in SEATS - state.holders}) == 1:
            weights = None
    report = dict(method="subset_dp" if weights is not None else "exchangeable",
                  sensitivity=[])
    if weights is not None:
        report["weights"] = list(weights)
    for speed in SPEEDS:
        risk = (_equal(state, hero, awards, speed) if weights is None
                else _weighted(state, hero, awards, weights, speed))
        transfers = [state.payment_per_winner * (1-len(SEATS)*p) for p in risk]
        payer_sum, transfer_sum = fsum(risk), fsum(transfers)
        if (not all(0 <= p <= 1+1e-12 for p in risk) or any(risk[s-1] for s in state.holders)
                or abs(payer_sum-1) > 1e-12 or abs(transfer_sum) > 1e-8):
            raise ArithmeticError("Squid payer mass or transfers do not reconcile")
        entry = dict(hero_risk=risk[hero-1], hero_transfer=transfers[hero-1])
        report["sensitivity"].append(dict(speed=speed, **entry))
        if speed == 1.:
            report.update(payer=risk, transfer=transfers,
                          payer_sum=payer_sum, transfer_sum=transfer_sum, **entry)
    return report
