from unittest import TestCase
from poker_ai_pro.base73 import run
from poker_ai_pro.offline_review.unified69 import estimate
from poker_ai_pro.offline_review.collapse151 import measure
from tests.spots55 import table


class Collapse(TestCase):
    def test_exact_three_row_game(self):
        # The first two mix at even odds. The largest mass alone is weaker
        # than a third row which never appears in this optimal mix.
        r=measure([[10,-10],[-10,10],[-2,-2]],[.5,.5,0.],0,2)
        self.assertEqual(r["full"]["mixed_minus_lead"],10.)
        self.assertEqual(r["full"]["best_single_minus_lead"],8.)
        self.assertEqual(r["full"]["mixed_minus_best_single"],2.)
        self.assertEqual(r["neutral_difference"],-10.)

    def test_signed_gap_without_pressure(self):
        r=measure([[5,-5],[-5,5]],[.5,.5],0,1)
        self.assertEqual(r["full"]["mixed_minus_lead"],5)
        self.assertEqual(r["physical"]["mixed_minus_lead"],-5)

    def test_panel_log_matches_certified_floor(self):
        q=run(table(3,"turn"),samples=400,refine=False,sampling_risk=True)
        ev=estimate(q,lambda _:"",require_verified=True)["ev95"]
        self.assertIn("单一建议审查",ev["detail"])
        self.assertAlmostEqual(ev["collapse151"]["full"]["mixed_floor"],q["baseline"]["solution"]["lower"])
