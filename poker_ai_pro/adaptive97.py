"""Bounded, reproducible group-sequential screening of neutral EV differences.

Allocate the two-sided error budget over ALL predeclared looks and raw plan
pairs, including skipped looks and both paths behind a single CHECK. This is
a finite-grid union bound with *approximate* t intervals for independent group
means. It is not an anytime-valid confidence sequence, a correction for model
bias or a guarantee about the winner of the separate robust strategy game.
"""
from math import sqrt
from statistics import NormalDist

from .paired71 import BATCH, LOOKS
from .sampling76 import GROUP, critical

DEFAULT_CAP = 1600
REGULAR = BATCH * LOOKS
ALPHA = .05


def grid(cap):
    """The cap is in trajectories. All possible looks are known before drawing."""
    if type(cap) is not int or not BATCH <= cap <= 30000 or cap % GROUP:
        raise ValueError("Adaptive cap must be 400–30000 complete grouped draws")
    return tuple(n for n in range(BATCH, REGULAR + 1, BATCH // 2) if n < cap) + (cap,)


def public(plan):
    return ["CHECK" if plan[0] == "CHECK_FREE" else plan[0], plan[1]]


class Schedule:
    """Observe only the named checkpoints, without restarting the draw stream."""

    def __init__(self, choices, cap=DEFAULT_CAP, *, risk=None):
        self.ordinary = grid(cap)
        self.risk = risk
        if risk and (cap != DEFAULT_CAP or risk.cap <= cap or risk.cap % GROUP):
            raise ValueError("Risk review requires the default grouped schedule")
        # Charge for the optional endpoint before drawing. Never allow a plain
        # precision forecast to spend the high-exposure reserve.
        self.grid = self.ordinary + ((risk.cap,) if risk else ())
        self.cap = self.grid[-1]
        self.next = BATCH
        self.choices = tuple(choices)
        self.pairs = len(choices) * (len(choices)-1) // 2
        self.alpha = ALPHA / (len(self.grid) * max(1, self.pairs))
        z = NormalDist().inv_cdf(1 - self.alpha/2)
        self.quantiles = {n: critical(z, n//GROUP) for n in self.grid}
        self.trace = []

    def inspect(self, paired, totals, valid=True):
        """Use the original fixed-n stress multiplier for exact policy replay.

        Stopping has its own stricter, look-adjusted critical values. Forecasts
        choose an inspection time only. Separation always uses fresh estimates.
        """
        n = paired.draws
        if n != self.next or paired.choices != self.choices:
            raise ValueError("Unexpected adaptive look or candidates")
        report = paired.inspect(totals, 0., valid, fixed=True)
        leader = report["leader"]
        cutoff = self.quantiles[n]
        comparisons = []
        for pair in report["pairs"]:
            i, j = pair["i"], pair["j"]
            if leader not in (i, j):
                continue
            k = j if i == leader else i
            if public(self.choices[leader]) == public(self.choices[k]):
                continue
            gap = pair["delta"] if i == leader else -pair["delta"]
            se = pair["se"]
            half = cutoff * se
            # No observed variation cannot rule out an unseen rare path.
            separated = se > 0 and gap > half
            comparisons.append(dict(plan=k, action=public(self.choices[k]),
                                    delta=gap, se=se, low=gap-half, high=gap+half,
                                    separated=separated))
        pending = [c for c in comparisons if not c["separated"]]
        next_n = projected = None
        if not valid:
            reason = "missing_total"
        elif not pending:
            if n < REGULAR and self.risk and self.risk.early(report, totals):
                next_n = REGULAR
                reason = "continue"
            else:
                reason = "separated"
        elif n in (self.ordinary[-1], self.cap):
            reason = "sample_cap"
        else:
            # Approximate future SE by inverse square-root scaling. A hopeless
            # projection still gets the original budget but no expensive extra
            # look unless updated differences suggest it could separate.
            projected = next((m for m in self.ordinary if m > n and
                all(c["se"] > 0 and c["delta"] > self.quantiles[m] * c["se"] * sqrt(n/m)
                    for c in pending)), None)
            if n < REGULAR:
                next_n = min(self.cap, REGULAR, projected or (n + BATCH))
                # After a 600/1000 look the regular limit is still on the grid.
            elif n == REGULAR and self.risk and self.risk.check(report, totals):
                next_n = self.cap
            elif projected:
                next_n = projected
            reason = "continue" if next_n else "unresolved"
            if n==REGULAR and next_n and next_n<=self.ordinary[-1]:
                # Never truncate a risk reserve. This is a complete original
                # endpoint, with all planned looks still charged to alpha.
                from .advice184 import defer_optional248
                if defer_optional248(n,next_n):
                    reason,next_n = "time_budget248",None
        overlap = bool(pending) if valid else None
        action = public(self.choices[leader]) if valid else None
        self.trace.append(dict(samples=n, groups=paired.n, leader=leader, action=action,
                               critical=cutoff, unresolved=len(pending) if valid else None,
                               projected=projected, next_samples=next_n, reason=reason))
        self.next = next_n
        closest = min(comparisons, key=lambda c: c["delta"], default=None)
        diagnostics = dict(method="paired_group_t_finite_grid_bonferroni", approximate=True,
                           scope="neutral_total_ev", alpha=ALPHA, alpha_per_pair_look=self.alpha,
                           pairs=self.pairs, grid=list(self.grid), cap=self.cap,
                           pilot=BATCH, samples=n, extra=n-BATCH, groups=paired.n,
                           group_size=GROUP, reason=reason, overlap=overlap, leader=action,
                           closest=closest, trace=list(self.trace), comparisons=comparisons)
        if self.risk:
            diagnostics["risk100"] = dict(self.risk.audit)
        report.update(reason=reason, overlap=overlap, looks=len(self.trace),
                      initial_overlap=(bool(self.trace[0]["unresolved"]) if valid else None),
                      plans=[list(p) for p in self.choices], adaptive97=diagnostics)
        return report


def describe(data):
    """Display neutral comparisons separately from the strategy-weight ranking."""
    audit = (data.get("paired71") or {}).get("adaptive97")
    if not audit or audit.get("samples") != data.get("samples"):
        return None
    pair = audit["closest"]
    if not pair:
        return None
    def name(plan):
        kind, target = plan
        label = {"FOLD":"弃牌", "CHECK":"过牌", "CALL":"跟到", "BET":"下注",
                 "RAISE":"加到", "ALL_IN":"全下到"}[kind]
        return label if kind in ("FOLD","CHECK") else label+str(target)
    start = "追加"+str(audit["extra"])+"次" if audit["extra"] else "首批"
    interval = ("未见波动，无法判定" if not pair["se"] else
                f"配对近似区间 [{pair['low']:+.2f}, {pair['high']:+.2f}]")
    status = "仍有候选未分开" if audit["overlap"] else "区间已分开"
    return (f"{start} · 中性 EV 差（{name(audit['leader'])}减{name(pair['action'])}）"
            f"{pair['delta']:+.2f} · {interval} · {status}")
