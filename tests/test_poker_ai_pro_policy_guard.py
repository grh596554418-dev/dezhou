from fractions import Fraction
from unittest import TestCase

from poker_ai_pro.g54.policy_guard import policy_comparison
from poker_ai_pro.g54.poker_math.value import single_pool_call
from poker_ai_pro.g54_conditioning import calibrated_tendency


class PolicyGuardTests(TestCase):
    def test_only_supported_advantage_can_replace_baseline(self):
        base = {"fold": 0., "call": 2.}
        updated = {"fold": 0., "call": 4.}
        policy = {"fold": 1.}
        self.assertEqual(policy_comparison(base, updated, policy, "call", [])["status"], "BASELINE_FALLBACK")
        adverse = [("tight response", {"fold": 0., "call": -2.})]
        decision = policy_comparison(base, updated, policy, "call", adverse)
        self.assertEqual((decision["status"],decision["minimum_advantage"]), ("BASELINE_FALLBACK",-2.))
        ordinary = [("value-heavy response", {"fold": 0., "call": 1.})]
        self.assertEqual(policy_comparison(base, updated, policy, "call", ordinary)["status"], "APPROVED")
        self.assertEqual(policy_comparison(base, updated, {}, "call", ordinary)["status"], "UNDECIDED")

    def test_chronological_calibration_and_single_pool_check(self):
        def series(n):
            return {"historical_as_of": 1000, "opportunity_series": {
                "vpip": [[None, [(1000-n+i, int(i % 5 < 4)) for i in range(n)]]]
            }}
        for count in (0, 5):
            self.assertIsNone(calibrated_tendency(series(count),"vpip","BB",1/3,lambda:None))
        small = calibrated_tendency(series(20),"vpip","BB",1/3,lambda:None)
        large = calibrated_tendency(series(50),"vpip","BB",1/3,lambda:None)
        self.assertGreater(large["mean"],small["mean"])
        self.assertGreater(large["effective_sample_count"],small["effective_sample_count"])
        # Gross 603, 3% capped at 18, cost 100 and winning share exactly 1/4.
        calc = single_pool_call(100,585,Fraction(1,4))
        self.assertEqual((calc["poker_ev"],calc["break_even_share"]),(Fraction(185,4),Fraction(20,117)))
