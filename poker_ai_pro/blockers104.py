"""Two live opponents. Condition their action-weighted ranges on disjoint hands."""
from bisect import bisect_right
from collections import Counter
from itertools import accumulate
from math import isfinite


def _weights(cdf, total, size):
    if len(cdf) != size or not total or total != cdf[-1]:
        raise ValueError("Inconsistent range support")
    # The engine assigns integral frequencies. Keep exact integer products even
    # when a narrow range makes cancellation in the complement severe.
    weights = []
    previous = 0
    for value in cdf:
        if not isfinite(value) or value < previous or value != int(value):
            raise ValueError("Expected nonnegative integer combo counts")
        weights.append(int(value) - previous)
        previous = int(value)
    return weights


def _marginal(combos, own, other):
    total = sum(other)
    cards = Counter()
    for (a,b), weight in zip(combos, other):
        cards[a] += weight
        cards[b] += weight
    # Intersection of the two blocked sets is exactly this physical combo.
    return [x*(total-cards[a]-cards[b]+y)
            for (a,b),x,y in zip(combos, own, other)]


def _select(cdf, u):
    # Bound the product away from the right edge, including trailing zeros.
    if not 0 <= u < 1:
        raise ValueError("Expected a uniform quantile")
    return bisect_right(cdf, min(int(u*cdf[-1]), cdf[-1]-1))


class Pair:
    """Inverse conditional sampling for collision-heavy proposals only."""
    def __init__(self, seats, combos, marginal, second):
        self.seats = seats
        self.combos = combos
        self.first = tuple(accumulate(marginal))
        self.second = second

    def draw(self, u, v):
        hand = self.combos[_select(self.first, u)]
        # Draw from the remaining support, no rejection or cache growth.
        index = _select(tuple(accumulate(
            weight if a not in hand and b not in hand else 0
            for (a,b),weight in zip(self.combos, self.second))), v)
        return {self.seats[0]: hand, self.seats[1]: self.combos[index]}


def condition(proposals, combos, scores, audits):
    """Both seats share the same ordered support of unique physical hands.

    Keep earlier action evidence and single-seat updated_mass as recorded.
    The new marginals concern only the current board. Never feed them back as
    independent proposals, which would count the blockers twice.
    """
    if len(proposals) != 2:
        return None
    seats = tuple(row[0] for row in proposals)
    x,y = (_weights(cdf,total,len(combos)) for _,cdf,total in proposals)
    masses = (_marginal(combos,x,y), _marginal(combos,y,x))
    joint = sum(masses[0])
    if joint <= 0 or joint != sum(masses[1]):
        raise ValueError("No consistent pair of opponent hands")
    product = sum(x)*sum(y)
    # Switch only when rejection would cost more than two proposals on average.
    direct = joint*2 < product
    for i, seat in enumerate(seats):
        tiers = [0,0,0]
        for hand, weight in zip(combos,masses[i]):
            tiers[scores[hand]] += weight
        before = [audits[seat]["updated_mass"].get(t,0.) for t in range(3)]
        after = [mass/joint for mass in tiers]
        audits[seat]["joint104"] = dict(
            other_seat=seats[1-i], compatible_probability=joint/product,
            before_mass=before, after_mass=after,
            delta=[b-a for a,b in zip(before,after)],
            sampler="conditional" if direct else "whole_proposal")
    return Pair(seats, combos, masses[0], y) if direct else None
