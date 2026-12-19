from unittest import TestCase
from unittest.mock import patch

import numpy as np

from poker_ai_pro.h5_stacks import shifted_compact_stack, stack_boxes


class CompactStackShiftTest(TestCase):
    def test_only_agreeing_complete_plate_reads_are_emitted(self):
        frame = np.zeros((984, 556, 3), dtype=np.uint8)
        rect = stack_boxes("compact")[0]
        x, y, right, bottom = rect
        with patch("poker_ai_pro.h5_stacks.plate_value", side_effect=[1347, 1347]):
            self.assertEqual(shifted_compact_stack(frame, 1, rect),
                             (1347, (x, y - 2, right, bottom - 2)))
        for reads in ([1347, 1317], [1347, None], [347, 347]):
            with self.subTest(reads=reads):
                with patch("poker_ai_pro.h5_stacks.plate_value", side_effect=reads):
                    self.assertIsNone(shifted_compact_stack(frame, 1, rect))
