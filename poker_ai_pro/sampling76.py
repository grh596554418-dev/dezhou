"""Independent randomized Latin hypercube groups for the training rollout."""
from bisect import bisect_right
from contextlib import contextmanager
from contextvars import ContextVar
from copy import copy
from math import sqrt
from random import Random
from statistics import NormalDist

from .effective75 import contestable
from .paired71 import Paired

GROUP = 20
_offline_training = ContextVar("offline_training158",default=False)


@contextmanager
def training_budget():
    """Only engine121 synthetic training runs may continue a rejected group."""
    token = _offline_training.set(True)
    try:
        yield
    finally:
        _offline_training.reset(token)



def deep_prices(plans, hero, opponents, initial, wagers, ante, bb):
    """Price only additional pressure, capped at the largest live response."""
    posted = initial["committed"]
    remaining = initial["remaining"]
    cap = min(posted[hero]+remaining[hero],
              max(posted[s]+remaining[s] for s in opponents))
    pot = ante + contestable(wagers, wagers[hero]-posted[hero]+cap)
    return [dict(effective_increase=max(0,min(target,cap)-initial["high"])
                 if kind in {"RAISE","BET","ALL_IN"} else 0, pot=pot, bb=bb)
            for kind,target in plans]


def column(rng):
    """One random permutation and independent within-cell jitter per coordinate."""
    values = [(i + rng.random()) / GROUP for i in range(GROUP)]
    if values[-1] >= 1.:
        values[-1] = 1.-2**-53
    rng.shuffle(values)
    return values


def deal(rng, quantiles, seats, combos, bits):
    """Product of the weighted seat ranges, conditioned on no shared cards.

    A collision discards the ENTIRE proposal. Replacing only the blocked seat
    would give early seats the wrong distribution. Retry draws are independent
    of the stratified first proposal and of each other.
    """
    end = len(combos)-1
    # Same proposals in the same order. Only formerly exhausted offline
    # draws can consume more random numbers. Impossible ranges still stop.
    for attempt in range(200000 if _offline_training.get() else 2000):
        seen = 0
        hands = {}
        for j, (seat, cdf, total) in enumerate(seats):
            u = rng.random() if attempt else quantiles[j]
            i = bisect_right(cdf, u*total, 0, end)
            if bits[i] & seen:
                break
            seen |= bits[i]
            hands[seat] = combos[i]
        else:
            return hands, attempt
    raise ValueError("Joint range sampling budget exceeded")


def trajectories(seed, seats, combos, bits, board, deck, max_raises, counts, pair104=None):
    """Generate one trajectory at a time. Candidates reuse all its uniforms."""
    rng = Random(seed)
    random = rng.random
    count = len(seats)
    streets = tuple(range(max(3, len(board)+1), 6))
    draws = 5-len(board)
    # At most one action per active player between successive increases.
    width = (count+1)*(max_raises+1)
    first = count+1
    dims = count + draws + first*(1+len(streets))
    while True:
        columns = [column(rng) for _ in range(dims)]
        for row in zip(*columns):
            if pair104 is not None:
                hands, retries = pair104.draw(row[0], row[1]), 0
            else:
                hands, retries = deal(rng, row, seats, combos, bits)
            counts["retries"] += retries
            counts["first_accepted"] += int(not retries)
            if draws:
                used = {c for h in hands.values() for c in h}
                pool = [c for c in deck if c not in used]
                # Inverse conditional CDF for each missing card, without replacement.
                runout = board + tuple(pool.pop(int(u*len(pool))) for u in row[count:count+draws])
            else:
                runout = board
            index = count+draws
            rolls = row[index:index+first]+tuple(random() for _ in range(width-first))
            later = {}
            for k in streets:
                index += first
                later[k] = row[index:index+first]+tuple(random() for _ in range(width-first))
            yield hands, runout, rolls, later


def critical(z, groups):
    """Cornish-Fisher approximation to the t quantile, groups >= 20."""
    df = groups-1
    return (z + (z**3+z)/(4*df) + (5*z**5+16*z**3+3*z)/(96*df**2)
            + (3*z**7+19*z**5+17*z**3-15*z)/(384*df**3)
            + (79*z**9+776*z**7+1482*z**5-1920*z**3-945*z)/(92160*df**4))


class Grouped(Paired):
    """Pair the candidates inside trajectories and estimate SE across groups.

    One independent observation is a complete group of GROUP deltas. Reuse the
    original screening schedule; elapsed time never changes baseline decisions.
    """
    def __init__(self, choices):
        super().__init__(choices)
        self.draws = 0
        self.partial = [0.]*len(choices)
        self.margins = [[0.,0.] for _ in choices]

    def add(self, deltas):
        self.draws += 1
        for i, v in enumerate(deltas):
            self.partial[i] += v
        if self.draws % GROUP:
            return
        row = [x/GROUP for x in self.partial]
        super().add(row)
        for stats, value in zip(self.margins, row):
            diff = value-stats[0]
            stats[0] += diff/self.n
            stats[1] += diff*(value-stats[0])
        self.partial = [0.]*len(row)

    def margin(self, index):
        return critical(NormalDist().inv_cdf(.975), self.n)*sqrt(
            max(0., self.margins[index][1])/(self.n*(self.n-1)))

    def inspect(self, totals, elapsed, valid=True, *, fixed=False):
        if self.n < 20 or self.draws != self.n*GROUP:
            raise ValueError("Expected complete independent groups")
        # Paired.inspect uses trajectory counts for the three scheduled looks.
        # Rescale M2 so it computes the SE of the group means instead.
        view = copy(self)
        view.n = self.draws
        view.z = critical(self.z, self.n)
        if fixed:
            pairs = []
            if valid:
                for i,j,delta,m2 in self.stats:
                    se = sqrt(max(0.,m2)/(self.n*(self.n-1)))
                    pairs.append(dict(i=i,j=j,delta=delta,se=se,
                                      low=delta-view.z*se,high=delta+view.z*se))
            leader = overlap = None
            if valid:
                leader = max(range(len(self.choices)), key=lambda i:(
                    sum(totals[self.choices[i]][:2]), self.choices[i][0] in ("CHECK","CHECK_FREE")))
                overlap = any(
                    leader in (p["i"],p["j"]) and
                    {self.choices[p["i"]][0],self.choices[p["j"]][0]} != {"CHECK","CHECK_FREE"} and
                    (p["se"]==0 or (p["low"]<=0 if leader==p["i"] else p["high"]>=0))
                    for p in pairs)
            report = dict(samples=self.draws,critical=view.z,reason="fixed",pairs=pairs,
                          leader=leader,overlap=overlap)
        else:
            scale = self.draws*(self.draws-1)/(self.n*(self.n-1))
            view.stats = [[i,j,delta,m2*scale] for i,j,delta,m2 in self.stats]
            report = Paired.inspect(view, totals, elapsed, valid)
            self.first, self.previous = view.first, view.previous
        report.update(groups=self.n,group_size=GROUP,method="paired_group_t_approx_bonferroni")
        return report
