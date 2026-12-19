import math
import unittest
from collections import Counter
from itertools import combinations

from poker_ai_pro.pf_ranges import CLASSES, COMBOS, DEPTHS, hand_class, strength, weight


class RangeTests(unittest.TestCase):
    def test_partition(self):
        deck = [rank+suit for suit in "shdc" for rank in "AKQJT98765432"]
        counts = Counter()
        for cards in combinations(deck, 2):
            name = hand_class(cards)
            self.assertEqual(name, hand_class(cards[::-1]))
            counts[name] += 1
        self.assertEqual(set(counts), set(CLASSES))
        self.assertEqual(Counter(counts.values()), {4:78, 6:13, 12:78})
        self.assertEqual(len(set(COMBOS)), 1326)
        self.assertEqual(hand_class(("Kd", "As")), "AKo")

    def test_depth_error(self):
        # Independent analytic log-depth reference from endpoint scores only.
        representatives = {hand_class(c): c for c in COMBOS}
        worst = 0.
        for cards in representatives.values():
            low, high = strength(cards, 20), strength(cards, 400)
            for bb in range(20, 401):
                expected = low + (high-low)*math.log(bb/20, 20)
                actual = strength(cards, bb)
                self.assertTrue(0 < actual <= 1)
                if bb in DEPTHS:
                    self.assertAlmostEqual(actual, expected)
                worst = max(worst, abs(actual-expected))
            self.assertEqual(strength(cards, 2), low)
            self.assertEqual(strength(cards, 600), high)
        self.assertLess(worst, .01)

    def test_likelihood_ratios(self):
        premium, weak = ("As", "Ac"), ("7d", "2c")
        def ratio(pos, *history):
            return weight(premium, 100, pos, history)/weight(weak, 100, pos, history)
        self.assertEqual(ratio("UTG"), 1.)
        self.assertGreater(ratio("BTN", ("raise", 4)), 1.)
        self.assertGreater(ratio("UTG", ("raise", 10)), ratio("UTG", ("raise", 3)))
        self.assertLess(ratio("BB", ("check", None)), 1.)
        self.assertGreater(ratio("UTG", ("call", 3)), ratio("BTN", ("call", 3)))
        self.assertGreater(ratio("BTN", ("call", 10)), ratio("BTN", ("call", 3)))
        self.assertGreater(ratio("BTN", ("raise", 3), ("allin", 100)), ratio("BTN", ("raise", 3)))
        for cards in COMBOS:
            self.assertTrue(0 < weight(cards, 40, "SB", (("limp", 1), ("call", 7))) <= 1)

    def test_bad_input(self):
        for cards in (("Ah", "Ah"), ("Aw", "Kh"), ("Kh",)):
            with self.assertRaises(ValueError):
                hand_class(cards)
        for depth in (0, -1, math.nan, math.inf):
            with self.assertRaises(ValueError):
                strength(("Js", "Ts"), depth)
        with self.assertRaises(ValueError):
            weight(("Js", "Ts"), 60, "CO", (("unknown", 2),))
