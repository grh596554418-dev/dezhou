import unittest
from unittest.mock import patch

import numpy as np

from poker_ai_pro.h5_stacks import stack_boxes, stack_value


class StackReaderTests(unittest.TestCase):
    def test_conflicting_digits_never_get_published(self):
        region = np.zeros((23, 59, 3), dtype=np.uint8)
        for candidates, expected in [([2552, 2552, 2592, None], None),
                                     ([2552, None, 2552, 255], 2552),
                                     ([None, 2688, None, None, None, None, None], None),
                                     ([None, 2085, 208, None, None, 2085, 2085], 2085),
                                     ([None, 2085, 208, None, 2086, 2085, 2085], None)]:
            with self.subTest(candidates=candidates), patch(
                "poker_ai_pro.h5_stacks.match_stack", side_effect=candidates
            ):
                self.assertEqual(stack_value(region), expected)

    def test_unknown_layout_and_covered_plate_produce_unknown(self):
        self.assertEqual(stack_boxes(None), [])
        self.assertEqual(len(stack_boxes("compact")), 9)
        region = np.full((23, 59, 3), (33, 65, 21), dtype=np.uint8)
        self.assertIsNone(stack_value(region))
