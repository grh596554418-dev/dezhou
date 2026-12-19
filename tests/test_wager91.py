from unittest import TestCase
from unittest.mock import patch

import numpy as np

from poker_ai_pro import money85, wager91 as w
from poker_ai_pro.observation import Field


class Wager91(TestCase):
    def setUp(self):
        self.frame = np.zeros((*w.REFERENCE_SIZE[::-1], 3), np.uint8)
        self.fields = {key: Field() for key in money85.KEYS}
        self.fields.update({"hero.to_act": Field(True, .85), "pot.total": Field(63, .79),
                            "pot.collected": Field(27, .79)})
        self.fields.update({f"seat.{i}.occupied": Field(True, .90) for i in range(1, 10)})
        self.rows = [(12, {12}), (24, {24})] + [(0, {0})]*7

    def recover(self, rows=None, *, undealt=False, commit=False):
        with (patch.object(w.evidence, "white_number", side_effect=[63, 27]),
              patch.object(w.h5, "white_number", return_value=None),
              patch.object(w, "plate_value", side_effect=[63, 27]),
              patch.object(w.evidence, "undealt_overlays", return_value=[undealt]+[False]*8),
              patch.object(w, "_read", side_effect=rows or self.rows)):
            args = self.frame, "compact", self.fields
            return money85.supplement(*args, None) if commit else w.recover(*args)

    def test_unique_visible_read_and_disputed_evidence_retained(self):
        self.assertEqual(self.recover(), (63, 27, (12, 24)+(0,)*7))
        before = self.fields["pot.total"]
        fields = self.recover(commit=True)
        self.assertEqual(fields["seat.2.bet"].value, 24)
        self.assertEqual(fields["seat.2.bet"].reason, "multi_mask_wagers_reconciled")
        self.assertIs(fields["pot.total"], before)
        self.setUp()
        self.fields["seat.1.bet"] = Field(13, .92)
        fields = self.recover(commit=True)
        self.assertEqual(fields["seat.1.bet"].value, 13)
        self.assertIsNone(fields["seat.2.bet"].value)
        self.assertEqual(fields["money85.proposal.seat.1.bet"].value, 12)

    def test_no_inference_from_residual_or_competing_whole_table_fits(self):
        for rows in ([None, (24, {24})], [(11, {11, 12}), (24, {24})],
                     [(12, {12, 10}), (24, {24, 26})]):
            self.assertIsNone(self.recover(rows+self.rows[2:]))
        self.assertIsNone(self.recover(undealt=True))
        for key, value in (("hero.to_act", False), ("seat.2.occupied", None),
                           ("seat.3.not_dealt", True), ("pot.collected", 63),
                           ("hand.settlement_banner", True), ("pot.total", 64)):
            with patch.dict(self.fields, {key: Field(value, .9)}):
                self.assertIsNone(self.recover())
        for geometry in ("full", None):
            self.assertIsNone(w.recover(self.frame, geometry, self.fields))

    def test_clear_and_obstructed_have_distinct_meanings(self):
        region = np.empty((23, 53, 3), np.uint8)
        region[:] = (100, 130, 20)
        self.assertEqual(w._read(region), (0, {0}))
        region[3:6, 5:15] = 0
        self.assertIsNone(w._read(region))
        region[3:15, 5:15] = 255
        self.assertIsNone(w._read(region))

    def test_distinct_masks_required_to_support_the_same_complete_number(self):
        region = np.empty((23, 53, 3), np.uint8)
        region[:] = (100, 130, 20)
        region[5:15, 16:21] = (30, 190, 210)
        region[4:7, 2:6] = (245, 160, 160)
        masks = []
        for n in range(3):
            mask = np.zeros(region.shape[:2], np.uint8)
            mask[5:15, 16:21] = 255
            mask[7+n, 19] = 0
            masks.append(mask)
        with (patch.object(w.evidence, "compressed_wager_mask", return_value=masks[0]) as scan,
              patch.object(w.evidence, "compact_wager_options", return_value={8}),
              patch.object(w.evidence, "match_digits", return_value=8) as strict):
            self.assertIsNone(w._read(region))
            scan.side_effect = masks*4
            self.assertEqual(w._read(region), (8, {8}))
            scan.side_effect = masks*4
            strict.side_effect = (8, 6, 8)
            self.assertIsNone(w._read(region))
