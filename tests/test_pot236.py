from pathlib import Path
from unittest import TestCase
import numpy as np

from poker_ai_pro.pot236 import line, covered_base


class PotLines236(TestCase):
    def test_joined_digits_and_truncated_pot(self):
        with np.load(Path(__file__).with_name("pot236.npz")) as data:
            for name, old, expected in (
                ("1-496-1", 1, 144), ("0-0-1", 10839, 1089),
                ("37-40-1", 150, 156), ("43-1855-1", 14, 1644),
                ("0-856-1", 3, None), ("5-498-1", 24, None),
                ("10-456-1", 26332, None), ("lower", 23, 2364),
            ):
                with self.subTest(name=name):
                    self.assertEqual(line(data[name],name!="lower",old), expected)

    def test_prefix_needs_single_balance(self):
        with np.load(Path(__file__).with_name("pot236.npz")) as data:
            region = data["5-3673-0"]
            self.assertIsNone(line(region,False,2))
            rows = [{168},{0},{0},{0},{0},{0},{0},{672},{168,166,163}]
            self.assertEqual(covered_base(region,1257,rows)[0],249)
            self.assertIsNone(covered_base(region,1257,rows[:-1]+[{168,169}]))
            self.assertIsNone(covered_base(region,1257,rows[:-1]+[set()]))
