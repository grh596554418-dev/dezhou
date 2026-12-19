from pathlib import Path
from unittest import TestCase
import numpy as np

from poker_ai_pro.replay_evidence import _wager_candidates
from poker_ai_pro.h5_831 import reconcile_wagers


class MultiSeat235(TestCase):
    def test_all_in_and_multiway_rows(self):
        with np.load(Path(__file__).with_name("stakes235.npz")) as data:
            for key, total, base, expected in (
                ("4-1105", 1113, 21, (48,0,948,0,0,48,48,0,0)),
                ("5-1921", 3114, 393, (0,1158,0,1158,270,135,0,0,0)),
                ("7-214", 255, 27, (6,54,54,54,54,6,0,0,0)),
                ("5-3673", 1257, 249, (168,0,0,0,0,0,0,672,168)),
            ):
                rows = [_wager_candidates(data[f"{key}-{n}"], True) for n in range(1,10)]
                self.assertEqual(reconcile_wagers(total, base, rows), expected)
                if key == "5-3673":
                    self.assertIsNone(reconcile_wagers(total, 2, rows))
                if key == "4-1105":
                    # Two independent sites support a five-chip reduction.
                    self.assertIsNone(reconcile_wagers(total - 5, base, rows))
