from types import SimpleNamespace as NS
from unittest import TestCase
from poker_ai_pro.round114 import advance,play_round,iter_round,SquidRound
from poker_ai_pro.bots113 import play_hand
from poker_ai_pro.table111 import deal


def result(*winners):
    return NS(main_winners=winners,pots=[NS(eligible=(1,2,3),winners=winners),
                                        NS(eligible=(2,3),winners=(3,))])


class Round114(TestCase):
    def test_only_unique_nonholder_in_main_pot(self):
        state = SquidRound(frozenset({1}),4)
        for winners in [(1,),(1,2),(2,3)]:
            self.assertEqual(advance(state,result(*winners)),(state,None))
        self.assertEqual(advance(state,result(2)),(SquidRound(frozenset({1,2}),4),2))
        for bad in [result(4),result(2,2),result()]:
            with self.assertRaises(ValueError):
                advance(state,bad)

    def test_payout_exactly_once(self):
        for bb in (4,6):
            state = SquidRound(frozenset({1,3,4,5,6,7,8}),bb)
            settled,award = advance(state,result(2))
            self.assertEqual(award,2)
            self.assertEqual(settled.transfers[9],-48*bb)
            self.assertEqual(settled.transfers[1],6*bb)
            self.assertEqual(sum(settled.transfers.values()),0)
            with self.assertRaises(ValueError):
                advance(settled,result(3))

    def test_replay_and_cash_accounting(self):
        a = play_round(190,hand=10)
        steps = list(iter_round(190,hand=10))
        self.assertTrue(a.complete)
        self.assertEqual(a.hands,len(steps))
        self.assertEqual(a.holders,steps[-1].after)
        self.assertEqual(len(a.holders),8)
        self.assertEqual(sum(a.net.values()),-a.rake)
        self.assertEqual([deal(190,s.hand,button=s.button).button for s in steps[:3]],[9,8,7])
        self.assertTrue(all(s.transfers is None for s in steps[:-1]))
        for i,s in enumerate(steps):
            self.assertEqual(s.hand,10+i)
            self.assertEqual(s.before,steps[i-1].after if i else ())
            self.assertEqual(s.result,play_hand(190,hand=s.hand,button=s.button,holders=s.before))
        for seat in range(1,10):
            self.assertEqual(a.net[seat],sum(s.result.net[seat] for s in steps)+a.transfers[seat])

    def test_no_payout_on_cutoff_or_duplicate_input(self):
        r = play_round(123,max_hands=1)
        self.assertFalse(r.complete)
        self.assertIsNone(r.transfers)
        self.assertEqual(r.net,r.chips)
        for options in [dict(holders=(2,2)),dict(holders=range(1,9)),dict(max_hands=0)]:
            with self.assertRaises(ValueError):
                play_round(123,**options)
