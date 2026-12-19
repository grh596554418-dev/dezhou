from hashlib import sha256
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import audit85
from poker_ai_pro.money85 import KEYS, balanced, supplement
from poker_ai_pro.observation import Field, Observation
from poker_ai_pro.replay_cues import supplemental_money_fields


class Money85(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((984, 556, 3), dtype=np.uint8)
        self.fields = {key: Field() for key in KEYS}
        self.fields["pot.total"] = Field(19, .90, reason="seat_amounts_reconciled")
        self.fields["pot.collected"] = Field(10, .79, reason="visible_numeric_display")
        self.proposal = (19, 10, [0, 9] + [0]*7)

    def test_unique_and_whole_table_only(self):
        for proposal in (None, (19, 10, [9]), (19, 10, [0]*9), (10, 10, [True, -1] + [0]*7),
                         (19, 10, [10, -1] + [0]*7), (19., 10, [9] + [0]*8)):
            self.assertFalse(balanced(proposal))
        with patch("poker_ai_pro.replay_cues.recover_encoded_money", return_value=self.proposal):
            previous = self.fields["pot.total"]
            supplemental_money_fields(self.frame, "compact", self.fields)
            self.assertIs(self.fields["pot.total"], previous)
            self.assertEqual(self.fields["seat.2.bet"].value, 9)
            self.assertEqual(self.fields["seat.1.bet"].value, 0)

    def test_first_seat_missing_never_overwrites_confirmed_read(self):
        for key in ("seat.2.bet", "pot.total", "pot.collected"):
            fields = self.fields.copy()
            fields[key] = previous = Field(1234, .93)
            with patch("poker_ai_pro.replay_cues.recover_encoded_money", return_value=self.proposal):
                supplemental_money_fields(self.frame, "compact", fields)
            self.assertIs(fields[key], previous)
            self.assertIsNone(fields["seat.1.bet"].value)
            self.assertIsNone(fields["seat.3.bet"].value)
            self.assertEqual(fields["money85.proposal." + key].reason, "unresolved_digit_conflict")

    def test_incomplete_ocr_cannot_be_resolved_by_arithmetic(self):
        self.fields["pot.total"] = Field(reason="pot_displays_conflict")
        self.fields["pot.total_candidate"] = Field(18, .55, reason="unresolved_original_ocr")
        supplement(self.frame, "compact", self.fields, self.proposal)
        self.assertIsNone(self.fields["pot.total"].value)
        self.assertIsNone(self.fields["seat.2.bet"].value)

    def test_dim_prefix_needs_matching_plate_and_independent_total(self):
        for plate, support, accepted in [(19, True, True), (19, False, False), (17, True, False)]:
            fields = self.fields.copy()
            fields["pot.collected"] = prefix = Field(1, .79, reason="visible_numeric_display")
            with patch("poker_ai_pro.money85.plate_value", return_value=plate), patch(
                    "poker_ai_pro.h5_831.white_number_supports", side_effect=[False, support]):
                supplement(self.frame, "compact", fields, (19, 19, [0]*9))
            self.assertEqual(fields["pot.collected"].value, 19 if accepted else 1)
            self.assertIs(fields["money85.original.pot.collected"], prefix)
            self.assertEqual(fields["seat.1.bet"].value, 0 if accepted else None)

    def test_raw_wager_cannot_be_discarded_if_still_supported(self):
        key = "seat.2.bet_candidate"
        for options, accepted in [({9}, True), ({9, 8}, False), (set(), False)]:
            fields = self.fields.copy()
            fields[key] = Field(8, .79, reason="unreconciled_visible_digits")
            with patch("poker_ai_pro.replay_evidence.compressed_wager_mask", return_value=np.ones((1, 1))), patch(
                    "poker_ai_pro.replay_evidence.compact_wager_options", return_value=options), patch(
                    "poker_ai_pro.replay_evidence.match_digits", return_value=None):
                supplement(self.frame, "compact", fields, self.proposal)
            self.assertEqual(fields["seat.2.bet"].value, 9 if accepted else None)
            self.assertEqual(fields[key].value, 8)
            self.assertEqual(fields["money85.proposal." + key].value, 9)

    def test_no_added_live_work_when_complete(self):
        fields = {key: Field(0, .9) for key in KEYS}
        with patch("poker_ai_pro.replay_cues.recover_encoded_money") as reader:
            supplemental_money_fields(self.frame, "compact", fields)
            reader.assert_not_called()


class Audit85(unittest.TestCase):
    def test_invalid_queries_fail_before_decode(self):
        for frames, keys in [([], KEYS), ([1, 1], KEYS), ([-1], KEYS), ([0], ["bad"]),
                             (range(7), KEYS), ([1], ["pot.total", "pot.total"])]:
            with self.assertRaises(ValueError):
                audit85.audit("missing.mp4", frames, keys)

    def test_image_pixels_verified_even_when_already_confident(self):
        fields = {key: Field(0, .91, (10, 15, 30, 22)) for key in KEYS}
        fields["pot.total"] = Field(15, .91, (10, 15, 30, 22))
        fields["pot.collected"] = Field(15, .91, (10, 45, 30, 52))
        fields["layout.table_variant"] = Field("compact", .9)
        obs = Observation("a", "b", 0, "c", fields)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "crop.png")
            with Image.new("RGB", (834, 1478), (1, 2, 3)) as image:
                image.save(path)
            with patch("audit85.LegacyVision") as vision, patch(
                    "audit85.recover_encoded_money", return_value=(16, 16, [0]*9)), patch(
                    "poker_ai_pro.rapid85.compare", return_value={"status": "ok", "conflicts": ["0:pot.total"]}) as rapid:
                vision.return_value.read.return_value = obs
                q = audit85.audit(path, [0], ["pot.total"])
                rapid.assert_not_called()
                self.assertNotIn("rapid", q)
                row = q["rows"][0]
                self.assertEqual(row["comparison"], "conflict")
                self.assertEqual(row["checked_value"], 15)
                self.assertEqual(row["rgb_sha256"], sha256(bytes((1, 2, 3))*140).hexdigest())
                self.assertEqual(q["conflicts"], ["0:pot.total"])
                self.assertIn("top-left", q["coordinates"])
                result = audit85.audit(path, [0], ["pot.total"], rapid=True)
                self.assertEqual(result["rows"], q["rows"])
                self.assertEqual(result["rapid"]["conflicts"], q["conflicts"])
                self.assertEqual(rapid.call_args.args[0][0][3], 15)
                with self.assertRaises(ValueError):
                    rapid.call_args.args[0][0][2].getpixel((0, 0))
                self.assertEqual(list(Path(folder).iterdir()), [path])


if __name__ == "__main__":
    unittest.main()

