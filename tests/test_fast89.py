"""Compact original-pixel cross-checks and exact glyph distance equivalence."""
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np

from poker_ai_pro import fast89, h5_831 as h5, replay_evidence
from poker_ai_pro.observation import Field


def display_frame():
    frame = np.zeros((984,556,3), np.uint8)
    template = next(g for key,g in h5.templates().items() if key.startswith("white_7_"))
    digit = cv2.resize(template, (5,11), interpolation=cv2.INTER_AREA)
    for rect in (h5.COMPACT_TOTAL, h5.COMPACT_BASE):
        a = h5.crop(frame, rect)
        left, top = (a.shape[1]-12)//2, (a.shape[0]-11)//2
        for delta in (0, 7):
            a[top:top+11,left+delta:left+delta+5] = digit[:,:,None]
    return frame


class Fast89(TestCase):
    def test_batched_distance_matches_each_template_exactly(self):
        rng = np.random.default_rng(44)
        for loader, prefixes, bet in (
            (h5.templates, ("white",), False), (h5.templates, ("hero","rank"), False),
            (replay_evidence.receipt_templates, ("white","fullwhite"), False),
            (replay_evidence.receipt_templates, ("compactstack","confirmedstack"), False),
            (h5.templates, ("digit",), True),
            (replay_evidence.receipt_templates, ("digit","compactbet"), True)):
            examples = [(k.split("_")[1], 0., v) for k,v in loader().items()
                        if k.startswith(tuple(p + "_" for p in prefixes))]
            if bet:
                examples.extend((d,.035,g) for color,d,_,g in h5.digit_templates() if color=="bet")
            for glyph in (examples[0][2], examples[-1][2],
                          rng.integers(0,256,(24,16),np.uint8).astype(np.float32)):
                reference = {}
                for digit, fee, sample in examples:
                    score = float(np.abs(glyph-sample).mean())/255 + fee
                    reference[digit] = min(reference.get(digit,1.),score)
                actual = fast89.rank(glyph,loader,prefixes,h5.digit_templates if bet else None)
                self.assertEqual(actual,sorted((score,k) for k,score in reference.items()))

    def test_independent_digits_and_unique_balance_bypass_external_ocr(self):
        frame = display_frame()
        fields = {f"seat.{i}.occupied":Field(True,.95) for i in range(1,10)}
        with patch.object(h5,"_pot_numbers",side_effect=AssertionError("unexpected external OCR")):
            h5.money(frame,Field,fields,True,"compact",encoded=True)
        self.assertEqual([fields[k].value for k in ("pot.total","pot.collected")],[77,77])
        self.assertTrue(all(fields[f"seat.{i}.bet"].value == 0 for i in range(1,10)))
        with patch.object(h5,"_pot_numbers", return_value=(77,77)) as ocr:
            h5.money(frame,Field,fields,False,"compact",encoded=True)
            self.assertIsNone(fields["pot.total"].value)
            ocr.assert_not_called()
            h5.money(frame,Field,fields,True,"full")
            ocr.assert_called_once()

    def test_unreadable_extra_ink_and_bad_balance_reach_original_path(self):
        frame = display_frame()
        def read(candidates):
            return fast89.compact_pair(frame,h5.COMPACT_TOTAL,h5.COMPACT_BASE,candidates)
        self.assertIsNone(read([{1}]+[{0}]*8))
        self.assertIsNone(read([set()]+[{0}]*8))
        self.assertIsNone(read([{0}]*8))
        h5.crop(frame,h5.COMPACT_BASE)[1,1] = 255
        self.assertIsNone(read([{0}]*9))
        fields = {f"seat.{i}.occupied":Field(True,.95) for i in range(1,10)}
        with patch.object(h5,"_pot_numbers",side_effect=RuntimeError()) as ocr:
            h5.money(frame,Field,fields,True,"compact")
            ocr.assert_called_once()
        self.assertIsNone(fields["pot.total"].value)
        self.assertIsNone(fields["seat.3.bet"].value)

    def test_full_digit_count_required_on_real_fixture(self):
        data = (Path(__file__).with_name("fixtures")/"h5_pot_1548.png").read_bytes()
        region = cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
        self.assertTrue(fast89._supported(region,1548))
        for candidate in (154,548,1111):
            self.assertFalse(fast89._supported(region,candidate))
