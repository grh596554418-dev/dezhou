"""Preserve the calibrated pixels, fallback semantics and stack thresholds."""
from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from poker_ai_pro import h5_831, h5_stacks, vision
from poker_ai_pro.calibration import H5_831, H5_ENCODED_SIZE, REFERENCE_SIZE
from poker_ai_pro.observation import Field
from poker_ai_pro.replay_cues import ReplayVision, normalized


class Vision89(TestCase):
    def test_same_canvas_for_rgb_alpha_gray_and_partial_content(self):
        rng = np.random.default_rng(89)
        for mode, size, rect in (("RGB", H5_ENCODED_SIZE, None), ("RGBA", (831, 1475), None),
                                 ("L", (686, 1197), (40, 9, 603, 1111))):
            with Image.fromarray(rng.integers(0, 256, (*size[::-1], 3), np.uint8)) as rgb:
                with rgb.convert(mode) as image:
                    x, y, w, h = rect or (0, 0, *size)
                    with image.convert("RGB") as source, source.crop((x, y, x+w, y+h)) as content:
                        old = cv2.resize(np.asarray(content)[:, :, ::-1], REFERENCE_SIZE,
                                         interpolation=cv2.INTER_AREA)
                    self.assertTrue(np.array_equal(normalized(image, rect), old))
                    self.assertEqual(image.size, size)
                    image.getpixel((1, 1))

    def test_replay_resizes_and_finds_layout_once_and_skips_redundant_grid(self):
        reader = ReplayVision(H5_831, None, None, (0, 0, *H5_ENCODED_SIZE), read_table_id=False)
        reader.ocr_available = False
        with (Image.new("RGB", H5_ENCODED_SIZE, (35, 145, 117)) as image,
              patch.object(vision, "normalized", wraps=normalized) as convert,
              patch.object(h5_831, "table_geometry", return_value="compact") as layout,
              patch.object(reader, "_cards", wraps=reader._cards) as old_grid,
              patch("poker_ai_pro.replay_cues.table_geometry", side_effect=AssertionError)):
            obs = reader.read(image, "frame", "source", 2)
            self.assertEqual(obs.status, "ok")
            self.assertEqual(obs.fields["layout.table_variant"].value, "compact")
            self.assertTrue(all(obs.fields[f"board.{i}"].value is False for i in range(1, 6)))
            convert.assert_called_once()
            layout.assert_called_once()
            old_grid.assert_not_called()
        with (Image.new("RGB", (100, 100)) as bad,
              patch.object(vision, "normalized") as convert):
            self.assertEqual(reader.read(bad, "next", "source", 3).status, "calibration_required")
            convert.assert_not_called()

    def test_unreadable_face_retains_legacy_grid_fallback(self):
        frame = np.zeros((984, 556, 3), dtype=np.uint8)
        fields = {}
        invoked = []
        def fallback():
            invoked.append(True)
            for slot in range(1, 6):
                fields[f"board.{slot}"] = Field(None, 0, reason="uncertain")
        h5_831.board_cards(frame, "compact", Field, fields, fallback=fallback)
        self.assertEqual(invoked, [True])
        self.assertTrue(all(fields[f"board.{n}"].reason == "uncertain" for n in range(1, 6)))

    def test_vector_distances_match_every_digit_and_original_margin(self):
        rng = np.random.default_rng(89)
        for h in range(9, 16):
            for w in range(2, 12):
                region = rng.integers(0, 256, (h, w), np.uint8)
                image = h5_831.glyph_image(region).ravel()
                expected = []
                for digit, samples in h5_stacks.stack_templates().items():
                    distances = np.abs(samples[:, 16:]-image).mean(axis=1)/255
                    score = float((distances+.25*np.abs(samples[:, 0]-w/h)).min())
                    expected.append((score, digit))
                self.assertEqual(h5_stacks._scores(region.tobytes(), h, w), sorted(expected))
        # Also include actual positive template matches in the comparison.
        for digit, samples in h5_stacks.stack_templates().items():
            sample = samples[0, 16:].astype(np.uint8).reshape(24, 16)
            scores = []
            for key, group in h5_stacks.stack_templates().items():
                distances = np.abs(group[:, 16:]-sample.ravel()).mean(axis=1)/255
                scores.append((float((distances+.25*np.abs(group[:, 0]-16/24)).min()), key))
            best, second, *_ = sorted(scores)
            expected = best[1] if best[0] <= .21 and second[0]-best[0] >= .037 else None
            self.assertEqual(h5_stacks.classify_glyph(sample.tobytes(), 24, 16), expected)

    def test_repeated_plate_thresholds_reuse_only_same_region(self):
        plate = np.full((23, 59, 3), 22, dtype=np.uint8)
        plate[6:18, 25:31] = 200
        with patch.object(h5_stacks, "_glyphs", wraps=h5_stacks._glyphs) as extract:
            read, _ = h5_stacks._reader(plate)
            for _ in range(5):
                read(.42)
            self.assertEqual(extract.call_count, 1)
            read(.52)
            self.assertEqual(extract.call_count, 2)
            h5_stacks._reader(plate)[0](.52)
            self.assertEqual(extract.call_count, 3)

