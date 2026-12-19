from copy import deepcopy
from unittest import TestCase

from poker_ai_pro.offline_review.unified69 import estimate, ranked


def fixture(matrix, *, lead=0, overlap=False):
    rows = [dict(action="BET", target=6*(i+1), total_ev=row[0],
                 policy_weight=float(i == lead), stress_min=min(row))
            for i, row in enumerate(matrix)]
    return dict(samples=400, actions=rows, paired71=dict(samples=400, overlap=overlap),
                baseline=dict(level="B", method="restricted_maximin", payoff=matrix))


class SensitivityWarning(TestCase):
    def show(self, data):
        before = deepcopy(data)
        decision = estimate(data, lambda _: "模拟下注建议")
        self.assertEqual(data, before)
        self.assertEqual(decision["actions"], ranked(data)[1])
        return decision

    def test_size_only_switch_includes_hidden_alternative(self):
        data = fixture([[30, 31], [12, 15], [11, 20], [2, 39]])
        result = self.show(data)
        self.assertTrue(result["scenario_sensitive"])
        self.assertIn("情景假设变化可能改变首选动作或金额", result["text"])
        self.assertFalse(result["sampling_overlap"])
        self.assertFalse(result["criterion_changed"])
        self.assertNotIn(24, [a["target"] for a in result["actions"]])

    def test_common_winner_with_ties_and_roundoff(self):
        result = self.show(fixture([[10, 2, 5], [10-1e-9, 4, 6], [8, 4, 6]], lead=1))
        self.assertFalse(result["scenario_sensitive"])
        self.assertEqual(result["text"], "模拟下注建议")
        # Pairwise overlaps in the tied maxima need not span every column.
        self.assertTrue(self.show(fixture([[1, 1, 0], [0, 1, 1], [1, 0, 1]]))["scenario_sensitive"])

    def test_distinct_from_criterion_and_sampling(self):
        data = fixture([[11, 1], [5, 5]], lead=1, overlap=True)
        data["actions"][1].update(action="CHECK", target=0)
        result = self.show(data)
        for key in ("criterion_changed", "sampling_overlap", "scenario_sensitive"):
            self.assertTrue(result[key])
        for message in ("稳健策略", "抽样误差", "情景假设"):
            self.assertIn(message, result["text"])

    def test_old_or_incomplete_data_does_not_imply_stability(self):
        data = fixture([[3, 0], [2, 1]])
        del data["baseline"]["payoff"]
        self.assertIsNone(self.show(data)["scenario_sensitive"])
        for matrix in ([], [[1]], [[3], [2, 4]], [[3, None], [2, 4]]):
            data["baseline"]["payoff"] = matrix
            self.assertIsNone(self.show(data)["scenario_sensitive"])
        data["baseline"].update(level="C", method="conditional_ev", payoff=[[3, 0], [2, 1]])
        self.assertIsNone(self.show(data)["scenario_sensitive"])
