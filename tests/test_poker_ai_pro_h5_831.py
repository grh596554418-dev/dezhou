from pathlib import Path
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from poker_ai_pro.calibration import Calibration, CalibrationError, H5_831
from poker_ai_pro.h5_831 import (COUNTER, TOTAL, WAGERS, gold_digits, hero_panels, money,
                                 reconcile_wagers, squid, table_geometry, templates)
from poker_ai_pro.input_size import TARGET_SIZE
from poker_ai_pro.observation import Field
from poker_ai_pro.video_geometry import match_geometry


class H5GeometryTests(unittest.TestCase):
    def money_frame(self, fixture, rect):
        frame = np.zeros((984, 556, 3), dtype=np.uint8)
        x, y, right, bottom = rect
        data = (Path(__file__).with_name("fixtures") / fixture).read_bytes()
        frame[y:bottom, x:right] = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        fields = {f"seat.{seat}.occupied": Field(True, .9) for seat in range(1, 10)}
        return frame, fields

    def test_pot_correction_needs_visible_digit_support(self):
        frame, fields = self.money_frame("h5_pot_1548.png", TOTAL)
        with patch("poker_ai_pro.h5_831.read_fields", return_value=[1648, 1548]):
            money(frame, Field, fields, True, "full")
        self.assertEqual(fields["pot.total"].value, 1548)
        self.assertEqual(fields["pot.total_candidate"].value, 1648)
        with patch("poker_ai_pro.h5_831.read_fields", return_value=[1648, 1234]):
            money(frame, Field, fields, True, "full")
        self.assertIsNone(fields["pot.total"].value)
        self.assertIsNone(fields["seat.3.bet"].value)

    def test_ambiguous_wager_can_reconcile_when_ocr_has_another_candidate(self):
        frame, fields = self.money_frame("h5_wager_438.png", WAGERS[2])
        with patch("poker_ai_pro.h5_831.read_fields", return_value=[1089, 651]), patch(
            "poker_ai_pro.h5_831.ocr_wagers", return_value=[None, None, 433, *([None]*6)]
        ):
            money(frame, Field, fields, True, "full")
        self.assertEqual(fields["seat.3.bet"].value, 438)

    def test_squid_holding_when_sprite_is_dimmed_in_event_125(self):
        fixtures = Path(__file__).with_name("fixtures")
        for label, expected in (("dimmed", "present"), ("absent", "absent")):
            with self.subTest(label=label):
                data = (fixtures/f"squid_seat5_{label}.png").read_bytes()
                patches = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
                frame = np.zeros((984, 556, 3), dtype=np.uint8)
                x1, y1, x2, y2 = COUNTER
                frame[y1:y2, x1:x2] = patches[:y2-y1, :x2-x1]
                frame[119:165, 325:367] = patches[:, 30:]
                fields = {f"seat.{seat}.occupied": Field(True, .9) for seat in range(1, 10)}

                def make(value, confidence, roi, reason):
                    return Field(value, confidence, roi, reason)

                squid(frame, make, fields, "compact")
                self.assertIsNotNone(fields["squid.remaining"].value)
                self.assertEqual(fields["squid.seat.5"].value, expected)

    def test_encoded_geometry_requires_explicit_registration(self):
        self.assertEqual(Calibration.from_size(H5_831, *TARGET_SIZE).content_rect,
                         (0, 0, 831, 1475))
        with self.assertRaises(CalibrationError):
            Calibration.from_size(H5_831, 834, 1478)
        self.assertEqual(Calibration.from_size(H5_831, 834, 1478, (0, 0, 834, 1478)).content_rect,
                         (0, 0, 834, 1478))

    def test_unknown_video_anchors_fail_closed(self):
        rng = np.random.default_rng(77)
        reference = cv2.GaussianBlur(rng.integers(0, 255, (1475, 831), dtype=np.uint8), (9, 9), 0)
        resized = cv2.resize(reference, (834, 1478))
        encoded = cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)
        self.assertEqual(match_geometry(reference, encoded)["content_rect"], [0, 0, 834, 1478])
        shifted = np.roll(encoded, 6, axis=1)
        self.assertIsNone(match_geometry(reference, shifted)["content_rect"])

    def test_money_filter_rejects_white_controls_and_chip_color(self):
        block = np.zeros((24, 44, 3), dtype=np.uint8)
        block[5:16, 2:9] = 250
        block[5:16, 12:19] = (230, 210, 10)
        block[5:16, 22:29] = (85, 221, 255)
        block[7:14, 23:28] = 0
        result = gold_digits(block)
        self.assertFalse(result[:, :20].any())
        self.assertTrue(result[:, 22:29].any())
        self.assertTrue({"counter6", "badge_left", "badge_right"} <= set(templates()))

    def test_only_unique_complete_wager_assignments_are_published(self):
        self.assertEqual(reconcile_wagers(120, 6, [{24}, {60, 90}, {0}]), (24, 90, 0))
        self.assertIsNone(reconcile_wagers(120, 6, [{24, 54}, {60, 90}]))
        self.assertIsNone(reconcile_wagers(120, 6, [{24}, set()]))

    def test_pot_ribbon_distinguishes_the_two_table_layouts(self):
        frame = np.full((984, 556, 3), 94, dtype=np.uint8)
        self.assertIsNone(table_geometry(frame))
        for name, top, bottom in (("compact", 249, 268), ("full", 259, 280)):
            frame[247:282, 240:317] = 94
            frame[top:bottom, 240:317] = 59
            self.assertEqual(table_geometry(frame), name)
            frame[top-3:top+4, 240:317] = 84
            self.assertIsNone(table_geometry(frame))

    def test_visible_hero_panels_require_two_bright_cards(self):
        frame = np.full((984, 556, 3), 60, dtype=np.uint8)
        frame[744:807, 232:275] = 248
        self.assertEqual(hero_panels(frame), ())
        frame[744:807, 280:323] = 248
        self.assertEqual(hero_panels(frame), ((232, 744, 275, 807), (280, 744, 323, 807)))
        frame[744:807, 280:323] = 147
        self.assertEqual(hero_panels(frame), ())
