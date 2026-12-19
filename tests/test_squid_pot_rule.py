import unittest
from poker_ai_pro.g54.poker_math.squid_round import SquidRound
from poker_ai_pro.g54.ev_pipeline import _squid_branch, EVIncomplete

class PotAward(unittest.TestCase):
    def test_split(self):
        r=SquidRound(frozenset(range(1,8)))
        for winners in ({1,8},{8,9},{1,8,9}):
            self.assertIs(r.after_hand(r.award_for_pot(winners)),r)
        self.assertIsNone(r.transfers)
    def test_repeat(self):
        self.assertIsNone(SquidRound(frozenset({2})).award_for_pot({2}))
    def test_closure(self):
        for bb in (4,6):
            for last in range(1,10):
                winners=set(range(1,10))-{last}
                win=min(winners)
                r=SquidRound(frozenset(winners-{win}),bb)
                closed=r.after_hand(r.award_for_pot({win}))
                self.assertEqual(closed.transfers[last],-48*bb)
                self.assertEqual(sum(closed.transfers.values()),0)
                self.assertTrue(all(closed.transfers[s]==6*bb for s in winners))
                self.assertTrue(_squid_branch(r,{}, {win})['closed'])
    def test_unknown(self):
        for bad in (set(),None,{10},{True}):
            with self.assertRaises(ValueError): SquidRound().award_for_pot(bad)
    def test_showdown_split(self):
        r=SquidRound(frozenset(range(1,8)))
        with self.assertRaisesRegex(EVIncomplete,'resolved pot'):
            _squid_branch(r,{'award_seat':8},{1,8},board=['Ac','Kc','Qc','Jc','Tc'],holes={1:['2s','3s'],8:['4d','5d']})


from types import SimpleNamespace
from poker_ai_pro.g54.ev_pipeline import _squid_from_pots

class MainPotOnly(unittest.TestCase):
    def setUp(self):
        self.r=SquidRound(frozenset(range(1,8)))
    def apply(self,main,side,payload):
        return _squid_from_pots(self.r,payload,[SimpleNamespace(winners=main),SimpleNamespace(winners=side)])
    def test_short_stack_wins_main(self):
        result=self.apply((8,),(9,),{})
        self.assertEqual(result["holders_after_hand"],list(range(1,9)))
        self.assertTrue(result["closed"])
    def test_no_fallback(self):
        for main in [(1,),(8,9),(1,8)]:
            payload={"payer_probabilities":{"8":[1,2],"9":[1,2]}}
            self.assertFalse(self.apply(main,(9,),payload)["closed"])
    def test_unknown_main(self):
        with self.assertRaises(EVIncomplete):self.apply((),(9,),{})
    def test_wrong_side_award(self):
        with self.assertRaises(EVIncomplete):self.apply((8,),(9,),{"award_seat":9})
