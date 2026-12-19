"""Full-crop and weak-OCR checks independent of archived table footage."""
import unittest
from unittest.mock import patch

import numpy as np

from poker_ai_pro import h5_831, money85, pot91
from poker_ai_pro.observation import Field


class Pot91(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((984, 556, 3), np.uint8)
        self.region = h5_831.crop(self.frame, h5_831.COMPACT_TOTAL)
        # Distinct threshold masks inside both independently cropped plates.
        self.region[3:13, 28:31] = 156
        self.region[3:13, 29:32] = 167
        self.region[3:13, 37:41] = 181
        self.proposal = (72, 52, [0, 20] + [0]*7)
        self.fields = {key: Field() for key in money85.KEYS}
        self.fields["pot.total"] = Field(712, .79, h5_831.COMPACT_TOTAL, "visible_numeric_display")
        self.fields["pot.collected"] = Field(52, .79, reason="visible_numeric_display")
        self.plates = self.enterContext(patch.object(pot91, "plate_value", return_value=72))
        self.digits = self.enterContext(patch.object(pot91, "_digits", return_value="72"))
        self.enterContext(patch.object(money85, "plate_value", return_value=None))

    def test_balance_and_all_original_field_details_retained(self):
        original = self.fields["pot.total"]
        out = money85.supplement(self.frame, "compact", self.fields, self.proposal)
        self.assertEqual([out[k].value for k in money85.KEYS], [72, 52, *self.proposal[-1]])
        self.assertIs(out["money85.original.pot.total"], original)
        self.assertEqual(out["money85.original.pot.total"].confidence, .79)
        self.assertEqual(out["money85.proposal.pot.total"].reason, "glyph_and_balance_support")
        self.assertEqual(self.plates.call_count, 2)

    def test_already_confirmed_wrong_base_or_bad_balance_never_replaced(self):
        for total, base, wager in [(Field(712, .90, reason="visible_numeric_display"), 52, 20),
                                   (Field(712, .79, reason="unrelated"), 52, 20),
                                   (self.fields["pot.total"], 54, 20), (self.fields["pot.total"], 52, 22)]:
            fields = dict(self.fields)
            fields["pot.total"] = total
            fields["pot.collected"] = Field(base, .79, reason="visible_numeric_display")
            out = money85.supplement(self.frame, "compact", fields, (72, 52, [0, wager]+[0]*7))
            if base != 52 or wager != 20:
                self.assertIsNone(out["pot.total"].value)
                self.assertIs(out["money85.original.pot.total"], total)
                self.assertEqual(out["money91.alternate.pot.total"].value, 72)
                self.assertIn("conflict", out["pot.total"].reason)
            else:
                self.assertIs(out["pot.total"], total)
            self.assertIsNone(out["seat.2.bet"].value)

    def test_cropped_digit_or_conflicting_plates_veto(self):
        self.region[3:13, 5:9] = 220
        self.assertFalse(pot91.confirm_total(self.frame, 72, 172))
        self.plates.assert_not_called()
        self.region[3:13, 5:9] = 0
        self.plates.side_effect = (72, 77)
        self.assertFalse(pot91.confirm_total(self.frame, 72, 172))

    def test_consistent_masks_and_no_counterevidence(self):
        self.digits.side_effect = ("72", "72", "77")
        self.assertFalse(pot91.confirm_total(self.frame, 72, 772))
        self.digits.side_effect = None
        self.region[self.region>0] = 170
        self.assertFalse(pot91.confirm_total(self.frame, 72, 772))
        with patch.object(h5_831, "white_number_supports", return_value=True):
            self.assertFalse(pot91.confirm_total(self.frame, 72, 772))

    def test_never_add_digits_replace_same_length_or_use_invalid_inputs(self):
        for new, old in [(712, 72), (72, 77), (0, 712), (72, "712"), (True, 712)]:
            self.assertFalse(pot91.confirm_total(self.frame, new, old))
        self.assertFalse(pot91.confirm_total(self.frame[1:], 72, 712))
        self.plates.assert_not_called()


class Glyphs91(unittest.TestCase):
    def test_complete_mask_required_and_ambiguous_digit_rejected(self):
        mask = np.zeros((17, 69), np.uint8)
        mask[3:13, 28:32] = 255
        with patch.object(h5_831, "rank_distances", return_value=[(.1, "7"), (.2, "5")]) as rank:
            self.assertEqual(pot91._digits(mask), "7")
            rank.return_value = [(.1, "7"), (.11, "5")]
            self.assertIsNone(pot91._digits(mask))
            rank.return_value = [(.1, "7"), (.2, "5")]
            mask[2, 23] = 255
            self.assertIsNone(pot91._digits(mask))


if __name__ == "__main__":
    unittest.main()
