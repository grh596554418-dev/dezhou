from unittest import TestCase
from copy import deepcopy
from poker_ai_pro.base73 import run
from poker_ai_pro.offline_review.unified69 import estimate
from tests.spots55 import table


class Causes(TestCase):
    def test_panel_content_and_immutable_order(self):
        r=table(3,"turn")
        q=run(r,samples=400,refine=False,sampling_risk=True)
        before=deepcopy(q)
        decision=estimate(q,lambda _:"",require_verified=True,snapshot=r["input_snapshot"])
        view=decision["ev95"]
        self.assertIn("不确定性来源",view["detail"])
        self.assertEqual(view["causes149"]["lead"],view["leader_policy"])
        self.assertEqual(q,before)
        self.assertTrue(view["causes149"]["exposure_checked"])

    def test_missing_groups_do_not_claim_stability(self):
        q=run(table(3,"turn"),samples=8,refine=False)
        v=estimate(q,lambda _:"",require_verified=True)["ev95"]
        self.assertIn("unmeasured",v["causes149"]["sources"])
        self.assertFalse(v["causes149"]["exposure_checked"])
