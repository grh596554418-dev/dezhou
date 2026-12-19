from itertools import count
from unittest import TestCase
from unittest.mock import patch

from poker_ai_pro.base73 import run
from tests.spots55 import table


class RepeatableBaseline(TestCase):
    def test_latency_cannot_change_the_solved_game(self):
        record = table(4, "flop")
        def solve_at(step):
            with patch("poker_ai_pro.g54_offline_tree.perf_counter", side_effect=count(0, step)):
                return run(record, seed=21)
        fast = solve_at(0)
        slow = solve_at(10)
        self.assertGreater(fast["samples"], 400)
        self.assertEqual(fast["samples"], slow["samples"])
        self.assertTrue(fast["baseline"]["payoff"])
        self.assertEqual(fast["baseline"]["payoff"], slow["baseline"]["payoff"])
        self.assertEqual(fast["actions"], slow["actions"])
        self.assertNotEqual(slow["paired71"]["reason"], "time_budget")
