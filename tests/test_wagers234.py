"""Original compressed wager crops only. No pot or button overlaps."""
from pathlib import Path
from unittest import TestCase
import numpy as np

from poker_ai_pro.replay_evidence import _wager_candidates
from poker_ai_pro.h5_831 import reconcile_wagers


class OrdinaryWagers234(TestCase):
    def test_sum_cannot_hide_dropped_digit_on_adjacent_seat(self):
        with np.load(Path(__file__).with_name("wagers234.npz")) as crops:
            rows = [_wager_candidates(crops[f"5-1197-{seat}"], True) for seat in (5, 6)]
        self.assertEqual(rows, [{60}, {6}])
        self.assertEqual(reconcile_wagers(108, 27, [{6},{3},{0},{0},*rows,{0},{6},{0}]),
                         (6, 3, 0, 0, 60, 6, 0, 6, 0))

    def test_soft_ink_requires_balance(self):
        with np.load(Path(__file__).with_name("wagers234.npz")) as crops:
            for name, total, base in (("4-91-2", 321, 213), ("5-3228-5", 396, 198)):
                row = _wager_candidates(crops[name], True)
                self.assertEqual(reconcile_wagers(total, base, [row]), (total - base,))
                self.assertIsNone(reconcile_wagers(total + 1, base, [row]))
                self.assertNotIn(0, row)
