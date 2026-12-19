"""One reserved training endpoint for uncertain, high-exposure leaders."""
from . import base73
from .adaptive97 import REGULAR, public
from .confidence76 import eligible_prices
from .g54_preflop_approx import means
from .sampling170 import NEAR_BB

RESERVE = 2400


def risk_plans(choices, prices):
    """Use the effective increase after excluding any unmatchable overhang."""
    deep = eligible_prices(choices, prices)
    return {p: price for p, price, marked in zip(choices, prices, deep, strict=True)
            if marked or (p[0] == "ALL_IN" and price["effective_increase"] > 0)}


class Preview:
    """Re-solve the same restricted game on the current prefix, using local rows.

    The raw totals, scenario accumulators and RNG are read-only. The provisional
    solve is never shown as the final decision. Only the ordinary final solve is
    eligible for verification and display.
    """
    cap = RESERVE

    def __init__(self, choices, prices, scenarios, reference, plan, record, history, seed):
        self.choices = tuple(choices)
        self.prices = dict(zip(choices, prices, strict=True))
        self.eligible = risk_plans(choices, prices)
        self.args = reference, plan, record, history, seed
        self.scenarios = scenarios
        # Matrix-only research has no binding to a hand, seat or legal wager.
        self.jam = next((p for p in self.eligible if p[0]=="ALL_IN"), None) if record.get("input_snapshot") else None
        self.audit = dict(checkpoint=REGULAR, endpoint=self.cap, triggered=False,
                          reason="not_checked", eligible=[list(c) for c in self.eligible])

    def _leaders(self, report, totals, overlap):
        plans = list(self.choices)
        if plans[-1][0] == "CHECK_FREE":
            # One public CHECK. Compare its two continuations on this prefix,
            # retaining the original reference even if CHECK_FREE wins.
            free = plans.pop()
            normal = ("CHECK", free[1])
            if sum(totals[free][:2]) > sum(totals[normal][:2]):
                plans[plans.index(normal)] = free
        rows = [dict(action=public(c)[0], target=c[1], **means(totals[c], report["samples"]))
                for c in plans]
        pairing = dict(report, plans=[list(p) for p in self.choices], overlap=overlap)
        preview = base73.policy(rows, self.scenarios, plans, *self.args, pairing=pairing,
                                deep_prices=[self.prices[c] for c in plans])
        neutral = self.choices[report["leader"]]
        robust = (plans[preview["sampling_risk"]["lead"]] if preview["level"] == "B"
                  else None)
        return neutral,robust,preview["level"]

    def _jam_review(self, report, totals, neutral, robust):
        gap = None
        if robust is not None:
            gap = ((sum(totals[robust][:2])-sum(totals[self.jam][:2])) /
                   (report["samples"]*self.prices[self.jam]["bb"]))
        reason = ("jam_lead" if self.jam in (neutral,robust) else
                  "jam_close" if gap is not None and abs(gap)<=NEAR_BB else "ordinary")
        return dict(samples=report["samples"],reason=reason,gap_bb=gap,near_bb=NEAR_BB,
                    neutral=list(neutral),policy=list(robust) if robust else None,
                    triggered=reason!="ordinary")

    def early(self, report, totals):
        """A separated neutral winner need not be the restricted policy winner."""
        if not self.jam:
            return False
        neutral,robust,level = self._leaders(report,totals,False)
        audit = self._jam_review(report,totals,neutral,robust)
        self.audit["early170"] = dict(audit,level=level,endpoint=REGULAR if audit["triggered"] else None)
        return audit["triggered"]

    def check(self, report, totals):
        if report["samples"] != REGULAR or self.audit["reason"] != "not_checked":
            raise ValueError("Expected one risk review at the regular budget")
        neutral,robust,level = self._leaders(report,totals,True)
        reasons = [source for source, choice in (("neutral", neutral), ("policy", robust))
                   if choice in self.eligible]
        if self.jam:
            audit = self._jam_review(report,totals,neutral,robust)
            self.audit["review170"] = audit
            if not reasons and audit["triggered"]:
                reasons.append("jam_close")
        self.audit.update(neutral=list(neutral), policy=list(robust) if robust else None,
                          level=level, overlap=True, triggered=bool(reasons),
                          sources=reasons, reason="high_exposure" if reasons else "ordinary_leaders",
                          neutral_price=self.prices[neutral],
                          policy_price=self.prices.get(robust))
        return bool(reasons)
