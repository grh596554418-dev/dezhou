import json
import unittest
from itertools import combinations

from poker_ai_pro.g54.poker_math.squid_round import SquidRound
from poker_ai_pro.squid57 import forecast


class SquidContinuation(unittest.TestCase):
    def test_every_holder_subset(self):
        for count in range(9):
            for holders in combinations(range(1, 10), count):
                state = SquidRound(frozenset(holders))
                f = forecast(state)
                self.assertAlmostEqual(sum(f['next_award'].values()), int(count < 8))
                self.assertAlmostEqual(sum(f['acquire'].values()), 8 - count)
                self.assertAlmostEqual(sum(f['payer'].values()), 1)
                self.assertAlmostEqual(sum(f['transfer'].values()), 0)
                for s, p in f['payer'].items():
                    self.assertAlmostEqual(p, 0 if s in holders else 1/(9-count))
                    self.assertAlmostEqual(f['transfer'][s], 36 - 324*p)
                    if s in holders:
                        self.assertEqual(f['acquire'][s], 0)
                        self.assertEqual(f['next_award'][s], 0)
                if count == 8:
                    self.assertEqual(f['transfer'], state.transfers)

    def test_weighted_three_and_self_loops(self):
        state = SquidRound(frozenset(range(4, 10)), 4)
        w = [1, 2, 4] + [8]*6
        f = forecast(state, w)
        json.dumps(f, allow_nan=False)
        self.assertEqual(f['next_award'][1], 1/7)
        self.assertAlmostEqual(f['payer'][1], 2/7*4/5 + 4/7*2/3)
        self.assertAlmostEqual(f['transfer'][1], 24 - 216*f['payer'][1])
        self.assertEqual(f, forecast(state, [v/2 for v in w]))
        for winners in [{1, 2}, {1, 9}, {9}]:
            state = state.after_hand(state.award_for_pot(winners))
            self.assertEqual(forecast(state, w), f)
        gained = state.after_hand(state.award_for_pot({1}))
        self.assertEqual(forecast(gained, w)['transfer'][1], 24.)
        self.assertEqual(forecast(gained, w)['payer'][2], 2/3)
        self.assertEqual(forecast(gained.after_hand(3), w)['transfer'][2], -192.)

    def test_sensitivity_and_cache_isolation(self):
        state = SquidRound()
        risks = [forecast(state, [x] + [1]*8)['payer'][1] for x in (.5, 1, 2)]
        self.assertGreater(risks[0], risks[1])
        self.assertGreater(risks[1], risks[2])
        forecast(state)['payer'][1] = 0
        self.assertEqual(forecast(state)['payer'][1], 1/9)

    def test_invalid_input(self):
        for bad in (0, True, -1, None, '1', float('inf'), float('nan')):
            with self.assertRaises(ValueError):
                forecast(SquidRound(), [1]*8 + [bad])
        for weights in ([], [1]*8, [1]*10, dict.fromkeys(range(9), 1)):
            with self.assertRaises(ValueError):
                forecast(SquidRound(), weights)
        with self.assertRaises(ValueError):
            forecast(None)
