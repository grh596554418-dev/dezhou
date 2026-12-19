from unittest import TestCase
from poker_ai_pro.g54_offline_tree import response_prior


class SizingPriorTest(TestCase):
    def test_large_all_in_retains_stronger_continue_range(self):
        def quote(tier,pay,all_in,raises):
            return response_prior(tier,pay=pay,effective=1100,increase=pay,pot=60,stack=1100,
                                  all_in=all_in,raises=raises,active=5,position="CO",bb=6)
        small_kind,small=quote(0,18,False,1)
        deep_kind,deep=quote(0,900,True,2)
        _,strong=quote(2,900,True,2)
        self.assertEqual((small_kind,deep_kind),("first","deep_all_in"))
        self.assertEqual(quote(0,18,False,2)[0],"reraise")
        self.assertLess(deep[1],small[1])
        self.assertGreater(strong[1],deep[1])
        self.assertEqual(deep[2],0)
        self.assertAlmostEqual(sum(strong),1)
