from unittest import TestCase
from poker_ai_pro.live_g54 import closing_call


class ClosingCallTest(TestCase):
    def test_only_full_unique_call_before_clean_street(self):
        amounts = [93,93,6,0,0,0,0,0,0]
        before = dict(street="preflop",frame=101,pot=333,contributions=amounts,
                      stack_candidates=[800,600,900,100,100,100,100,100,100])
        after = dict(street="flop",frame=104,pot=420,collected=420,contributions=[0]*9,
                     stack_candidates=[800,600,813,100,100,100,100,100,100])
        action=closing_call(before,after,{1,2,3},amounts)
        self.assertEqual((action.seat,action.amount,action.evidence),(3,87,"101:104:closing_call_at_street_change"))
        self.assertIsNone(closing_call(before,after,{1,2,3,4},amounts))
        self.assertIsNone(closing_call(before,dict(after,pot=421,collected=421),{1,2,3},amounts))
        self.assertIsNone(closing_call(before,dict(after,contributions=[1]+[0]*8),{1,2,3},amounts))
        self.assertIsNone(closing_call(before,dict(after,street="turn"),{1,2,3},amounts))
        short=dict(before,stack_candidates=[800,600,87,100,100,100,100,100,100])
        exhausted=dict(after,stack_candidates=[800,600,0,100,100,100,100,100,100])
        self.assertIsNone(closing_call(short,exhausted,{1,2,3},amounts))
