from unittest import TestCase
from poker_ai_pro.offline_review.training_capture import display


class TopTrainingActionsTest(TestCase):
    def test_unrounded_order_and_stable_ties(self):
        rows=[dict(action="RAISE",target=t,chip_ev=0,total_ev=v)
              for t,v in ((12,1.011),(24,1.019),(36,1.019),(60,1.009))]
        visible=display({"actions":rows}).splitlines()[1]
        self.assertIn("24",visible)
        self.assertIn("36",visible)
        self.assertLess(visible.index("24"),visible.index("36"))
        self.assertNotIn("60",visible)
        self.assertEqual(visible.count("+1.0"),3)
        self.assertEqual(display({"actions":rows[:1]}).splitlines()[1].count("+1.0"),1)

    def test_missing_squid_uses_chip_ev_for_every_candidate(self):
        rows=[dict(action="RAISE",target=t,chip_ev=chip,total_ev=total)
              for t,chip,total in ((12,-2,100),(24,2,None),(36,1,99),(60,-3,200))]
        heading,visible,*_=display({"actions":rows}).splitlines()
        self.assertIn("\u9c7f\u9c7c\u9879\u672a\u77e5",heading)
        self.assertIn("24 +2.0",visible)
        self.assertIn("36 +1.0",visible)
        self.assertNotIn("60",visible)
        self.assertEqual(visible.count("\u724c\u6c60"),3)
