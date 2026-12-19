from dataclasses import replace
from random import Random
import unittest

from poker_ai_pro.g54.poker_math.ledger import Action, build_ledger, drop_refund
from poker_ai_pro.g54.poker_math.settlement import (
    ScenarioRules, layer_pots, payout, settle, split_payout, take_rake
)


POLICY = ScenarioRules("test only", "always", "eligible_contested", "floor",
                       "proportional", "clockwise_after_button")
BOARD = ("As", "Ks", "Qs", "Js", "Ts")
HANDS = {1: ("5h", "5d"), 2: ("2h", "3d")}


class PotTests(unittest.TestCase):
    def test_mapped_clockwise_and_synthetic_numbering(self):
        ledger = build_ledger({1:100,2:100,3:100}, 1, 2, (
            Action("preflop",3,"fold"), Action("preflop",1,"wager",3,"incremental"),
            Action("preflop",2,"check")), closed=True)
        args = dict(board=BOARD, holes=HANDS, rules=POLICY, button=3)
        self.assertEqual(dict(settle(ledger, **args).payouts), {1:11, 2:10})
        mapped = settle(ledger, **args, clockwise_order=[2,1,3])
        self.assertEqual(dict(mapped.payouts), {1:10, 2:11})
        self.assertEqual(payout(mapped.pots, (0,), {1:0,2:0}, 3, 2, clockwise_order=[2,1,3]), 11)
        with self.assertRaises(ValueError):
            split_payout(21,0,(1,2),3,clockwise_order=[1,1,3])

    def test_dead_money_does_not_create_spurious_odd_tokens(self):
        # Dead money would otherwise induce two separate split remainders.
        wagers = {1:7,2:7,3:7,4:2,5:1}
        antes = dict.fromkeys(wagers,3)
        raw = layer_pots(antes, wagers, [1,2,3])
        self.assertEqual([p.gross for p in raw], [20,4,15])
        pots = layer_pots(antes, wagers, [1,2,3], merge=True)
        self.assertEqual([p.gross for p in pots], [39])
        self.assertEqual(payout(pots,(0,),{1:0,2:0,3:0},5,1),13)

    def test_two_tables_do_not_share_caps(self):
        for bb in (4,6):
            ante = bb//2
            ledger = build_ledger({1:600+ante,2:580+ante},1,2,(
                Action("preflop",1,"wager",600,"raise_to"),
                Action("preflop",2,"wager",580-bb,"incremental")),closed=True,big_blind=bb)
            self.assertEqual(ledger.balances("ante"),{1:ante,2:ante})
            self.assertEqual(ledger.balances("blind"),{1:ante,2:bb})
            result = settle(ledger,board=BOARD,holes=HANDS,rules=POLICY)
            self.assertEqual(result.refunds, ((1,20),))
            self.assertEqual(result.rake_total,3*bb)
            self.assertEqual((result.gross_residual,result.net_residual),(0,0))
            self.assertIsNone(settle(ledger,board=BOARD,holes=HANDS).rake_total)
        for bb in (True,4.0,5):
            with self.assertRaises(ValueError):
                build_ledger({1:30,2:30},1,2,big_blind=bb)

    def test_random_layers_against_per_chip_reference(self):
        rand = Random(37049)
        for _ in range(500):
            bb = rand.choice([4,6])
            seats = list(range(1,rand.randint(2,9)+1))
            stakes = {s:rand.randint(0,185) for s in seats}
            active = {s for s in seats if rand.random()<.6}
            active.add(max(stakes,key=stakes.get))
            before = sum(stakes.values())
            top, refund = drop_refund(stakes, active)
            self.assertEqual(before, sum(stakes.values())+refund)
            self.assertIn(top,active)
            expected = {tuple(sorted(active)):len(seats)*(bb//2)}
            for level in range(1,max(stakes.values())+1):
                paid = [s for s in seats if stakes[s]>=level]
                eligible = tuple(s for s in paid if s in active)
                expected[eligible] = expected.get(eligible,0)+len(paid)
            pots = layer_pots(dict.fromkeys(seats,bb//2),stakes,active,merge=True)
            self.assertEqual([(p.eligible,p.gross) for p in pots],list(expected.items()))
            gross = sum(expected.values())
            for alloc in ("main_first","proportional"):
                total,fees=take_rake(pots,BOARD,replace(POLICY,allocation=alloc),[],big_blind=bb)
                self.assertEqual(total,min(gross*3//100,3*bb))
                self.assertEqual(sum(fees),total)
                ranks={s:rand.randrange(3) for s in active}
                result=[payout(pots,fees,ranks,1,s) for s in seats]
                self.assertEqual(sum(result)+total,gross)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            drop_refund({1:40,2:12},{2})
        with self.assertRaises(ValueError):
            build_ledger({1:50,2:50},1,2,closed="false")
        for v in (-1,1.5,True):
            with self.assertRaises(ValueError):
                layer_pots({}, {1:3,2:v}, (1,2))
