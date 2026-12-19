"""Cross-path ranking and range equity checks."""
from fractions import Fraction
from random import Random
import unittest

from poker_ai_pro.g54.poker_math import cards, equity as core
from poker_ai_pro.poker_math import cards as legacy_cards, equity as legacy
from poker_ai_pro.g54.poker_math.equity import Combo, equity


class SharedEquity(unittest.TestCase):
    def test_shared(self):
        self.assertIs(cards.best_rank, legacy_cards.best_rank)
        self.assertIs(cards.showdown_ranks, legacy_cards.showdown_ranks)
        self.assertIs(core.Combo, legacy.Combo)
        self.assertIs(core.equity, legacy.equity)

    def test_oracle(self):
        rng = Random(3651)
        for size in (5, 6, 7):
            for _ in range(1200):
                hand = rng.sample(cards.DECK, size)
                self.assertEqual(cards.best_rank(hand), cards.reference_rank(hand), hand)
        for size in range(2, 10):
            for _ in range(32):
                draw = rng.sample(cards.DECK, 5+2*size)
                hands = {i:draw[3+2*i:5+2*i] for i in range(1,size+1)}
                self.assertEqual(cards.showdown_ranks(draw[:5], hands),
                                 cards.reference_showdown(draw[:5], hands))

    def test_reject_invalid(self):
        for text in ("2s 3s 4s 5s", "As As Ad 2c 3h", "As Ks 8s 2s 3z"):
            with self.assertRaises(ValueError):
                cards.five_rank(text.split())
        for invalid in (True, 1.0, 0, 10):
            with self.assertRaises(ValueError):
                equity("2c 3d 4s 5h 6h".split(), {1:[Combo(("As","Ah"))]}, pools=((invalid,),))

    def test_multiway_split(self):
        board = "Ac Kc Qc Jc Tc".split()
        for n in range(2, 10):
            ranges = {i: [Combo(cards.DECK[2*i-2:2*i])] for i in range(1,n+1)}
            result = equity(board, ranges, pools=[tuple(ranges), (1,2), (2,)])
            for p in result.pools:
                for seat in p.eligible:
                    self.assertEqual(p.shares[seat], Fraction(1,len(p.eligible)))
                    self.assertEqual(p.tie_probabilities[seat], int(len(p.eligible)>1))
                    self.assertEqual(p.win_probabilities[seat], int(len(p.eligible)==1))

    def test_weighted_multiway(self):
        ranges = {1:[Combo(("Ac","As"))], 2:[Combo(("Qd","Qs"),3),Combo(("Ah","Ad"))],
                  3:[Combo(("Qc","Jh")), Combo(("Ah","Ad"),2)]}
        board = "2h 4h 7s 9c Td".split()
        args = dict(pools=((1,2,3),(2,3)))
        r = equity(board, ranges, **args)
        self.assertEqual(r, equity(board, ranges, reference=True, **args))
        self.assertEqual(r.total_weight, 10)
        self.assertEqual(r.pools[0].shares, {1:Fraction(13,20),2:Fraction(1,20),3:Fraction(3,10)})
        self.assertEqual(r.pools[1].shares, {2:Fraction(2,5),3:Fraction(3,5)})
        args.update(method="sample", samples=256, seed=309)
        self.assertEqual(equity(board, ranges, **args), equity(board, ranges, reference=True, **args))

    def test_large_weights_and_blocked(self):
        board = "2h 4h 7s 9c Td".split()
        ranges = {1:[Combo(("Ac","As"),10**340)], 2:[Combo(("Qd","Qs"))]}
        self.assertEqual(equity(board, ranges, method="sample", samples=8, seed=2).pools[0].shares[1],1)
        ranges[2]=[Combo(("Ac","Ad"))]
        with self.assertRaises(ValueError):
            equity(board, ranges)
