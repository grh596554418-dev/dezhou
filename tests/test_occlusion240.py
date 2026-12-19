from pathlib import Path
from unittest import TestCase
import numpy as np

from poker_ai_pro.h5_831 import COMPACT_BASE, COMPACT_TOTAL, TOTAL, crop
from poker_ai_pro.observation import Field
from poker_ai_pro.pot236 import calibrate


class PotOcclusion240(TestCase):
    def test_originally_unreadable_pots_require_complete_centered_digits(self):
        with np.load(Path(__file__).with_name("occlusion240.npz")) as examples:
            for key, rect, expected in (
                ("5-2623", COMPACT_TOTAL, None),
                ("5-3170", COMPACT_BASE, None),
                ("5-4327", COMPACT_BASE, None),
                ("3-302", COMPACT_TOTAL, 279),
                ("35-148", TOTAL, 105),
            ):
                with self.subTest(case=key):
                    frame = np.zeros((984,556,3),np.uint8)
                    crop(frame,rect)[:] = examples[key]
                    fields = {f"seat.{n}.bet":Field() for n in range(1,10)}
                    fields.update({"pot.total":Field(),"pot.collected":Field()})
                    calibrate(frame,"full" if rect==TOTAL else "compact",fields)
                    self.assertEqual(fields["pot.collected" if rect==COMPACT_BASE else "pot.total"].value,
                                     expected)
                    self.assertIsNone(fields["seat.1.bet"].value)
