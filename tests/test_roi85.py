import os
import unittest
from unittest.mock import Mock, patch

import numpy as np

from poker_ai_pro import h5_831 as h5, h5_stacks, replay_evidence
from poker_ai_pro.observation import Field
from poker_ai_pro.roi85 import CACHE, RegionCache


class RegionTests(unittest.TestCase):
    def setUp(self):
        CACHE.clear()
        self.addCleanup(CACHE.clear)

    def test_exact_noncontiguous_and_mutation(self):
        pixels = np.zeros((8, 12), np.uint8)[:, ::2]
        compute = Mock(side_effect=range(4))
        def read(area):
            return CACHE.read("test", (area,), (), compute)
        self.assertEqual(read(pixels), 0)
        self.assertEqual(read(pixels.copy()), 0)
        self.assertEqual(read(pixels.copy().reshape(12, 4)), 1)
        self.assertEqual(read(pixels.view(np.int8)), 2)
        pixels[-1, -1] = 1
        self.assertEqual(read(pixels), 3)
        self.assertEqual(CACHE.stats()["hits"], 1)

    def test_limits_and_bypass(self):
        cache = RegionCache(max_entries=2, max_bytes=11)
        compute = Mock(side_effect=range(9))
        def read(n, color=0):
            return cache.read("test", (np.full(n, color, np.uint8),), (), compute)
        self.assertEqual(read(2), 0)
        self.assertEqual(read(3), 1)
        self.assertEqual(read(2), 0)
        self.assertEqual(read(4), 2)
        self.assertEqual(cache.stats()["pixel_bytes"], 6)
        self.assertEqual(read(11), 3)
        self.assertEqual(cache.stats()["entries"], 1)
        self.assertEqual(read(12), 4)
        self.assertEqual(read(12), 5)
        with cache.disabled():
            self.assertEqual(read(11), 6)
        self.assertEqual(read(11), 3)
        cache.clear()
        self.assertEqual(read(11), 7)
        self.assertEqual(cache.stats()["hits"], 0)

    def test_pots_joint_input_and_ocr_context(self):
        frame = np.zeros((984, 556, 3), np.uint8)
        def read(geometry="full", encoded=False):
            return h5._pot_numbers(frame, h5.TOTAL, h5.BASE, geometry, encoded)
        with patch.object(h5, "read_fields", return_value=[7, 6]) as reader:
            self.assertEqual(read(), (7, 6))
            frame[0, 0] += 1
            self.assertEqual(read(), (7, 6))
            self.assertEqual(reader.call_count, 1)
            h5.crop(frame, h5.TOTAL)[0, 0, 0] += 1
            read()
            h5.crop(frame, h5.BASE)[-1, -1, 2] += 1
            read()
            read(encoded=True)
            read(geometry="compact")
            with patch.dict(os.environ, TESSDATA_PREFIX="isolated_test"):
                read()
            self.assertEqual(reader.call_count, 6)
        with patch.object(h5, "read_fields", return_value=[9, 7]):
            self.assertEqual(read(), (9, 7))

    def test_retry_after_partial_or_failed_ocr_and_recompute_balance(self):
        frame = np.zeros((984, 556, 3), np.uint8)
        fields = {f"seat.{i}.occupied": Field(True, .9) for i in range(1, 10)}
        with patch.object(h5, "read_fields", side_effect=[RuntimeError(), [None, 5], [5, 5]]) as reader:
            for expected in (None, None, 5):
                h5.money(frame, Field, fields, True, "full")
                self.assertEqual(fields["pot.total"].value, expected)
            self.assertEqual(fields["seat.2.bet"].value, 0)
            with patch.object(h5, "gold_digits", return_value=np.ones((11, 11), np.uint8)), \
                    patch.object(h5, "match_digits", return_value=1), \
                    patch.object(h5, "ocr_wagers", return_value=[None]*9), \
                    patch.object(h5, "ambiguous_wagers", return_value=set()):
                h5.money(frame, Field, fields, True, "full")
                self.assertIsNone(fields["seat.2.bet"].value)
            self.assertEqual(reader.call_count, 3)
            self.assertEqual(CACHE.stats()["by_reader"]["pot"]["hits"], 1)
            h5.money(frame, Field, fields, False, "full")
            self.assertIsNone(fields["pot.total"].value)

    def test_plate_levels_and_receipt_template_selectors(self):
        region = np.zeros((23, 59, 3), np.uint8)
        with patch.object(h5_stacks, "_plate_value", side_effect=[None, 100, 200]) as reader:
            self.assertIsNone(h5_stacks.plate_value(region))
            self.assertEqual(h5_stacks.plate_value(region), 100)
            self.assertEqual(h5_stacks.plate_value(region), 100)
            self.assertEqual(h5_stacks.plate_value(region, (.4,)), 200)
            self.assertEqual(reader.call_count, 3)
        with patch.object(replay_evidence, "number_from_glyphs", side_effect=[4, 5, 6]):
            self.assertEqual(replay_evidence.white_number(region), 4)
            self.assertEqual(replay_evidence.white_number(region, extra="fullwhite"), 5)
            self.assertEqual(replay_evidence.white_number(region, "stack"), 6)
            self.assertEqual(replay_evidence.white_number(region), 4)

    def test_glyph_scores_are_not_shared_mutable_lists(self):
        pixels = np.ones((9, 4), np.uint8)
        scores = h5.wager_glyph_scores(pixels)
        expected = scores.copy()
        scores.clear()
        self.assertTrue(expected)
        self.assertEqual(h5.wager_glyph_scores(pixels), expected)
        self.assertEqual(CACHE.stats()["by_reader"]["wager"]["hits"], 1)
