from unittest import TestCase
from poker_ai_pro.offline_review.confidence147 import describe
from poker_ai_pro.offline_review.profile77 import build
from tests.test_profiles77 import query,sample
from tests.test_ui77 import fixture


class Confidence147(TestCase):
    def test_verified_only_when_disjoint_holdout_improved(self):
        data=fixture(sample())
        self.assertIn("个人通过异源留出",build(data)["detail"])
        row=data["history_responses"]["example"]
        self.assertGreater(describe(row)["brier_gain"],0)
        for update in (dict(shared_source=True),dict(peer_brier=0),dict(holdout_hands=2),
                       dict(personal_brier=float("nan"))):
            broken=dict(row,personal_validation=dict(row["personal_validation"],**update))
            self.assertEqual(describe(broken)["tier"],"unverified")

    def test_distinct_fallbacks(self):
        self.assertEqual(describe(query([])[2])["tier"],"generic")
        r=query([dict(r,source_sha256="same",depth=None) for r in sample()],player=None)[2]
        self.assertEqual(describe(r)["tier"],"group")
        self.assertIn("单一来源",describe(r)["text"])
        self.assertIn("未知深度",describe(r)["text"])
