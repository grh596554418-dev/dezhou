from copy import deepcopy
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from poker_ai_pro.offline_review import wagers195 as w
from poker_ai_pro.observation import Field


class TestIndependentChipDisplay(TestCase):
    def setUp(self):
        self.image = np.zeros((984, 556, 3), dtype=np.uint8)
        self.obs = SimpleNamespace(status="ok", fields={
            "surface": Field("table", .9),
            "pot.total": Field(142, .79),
            "pot.collected": Field(10, .79),
            **{f"seat.{i}.bet": Field() for i in range(1, 10)}})
        self.options = [{42, 47}, {0}, {80, 90}] + [{0}] * 6

    def solve(self, options=None):
        with patch.object(w, "table_geometry", return_value="compact"), \
                patch.object(w, "_options", side_effect=options or self.options):
            return w.display_wagers(self.obs, self.image)

    def test_same_frame_unique_combination_only(self):
        before = deepcopy(self.obs)
        self.assertEqual(self.solve(), (42, 0, 90, 0, 0, 0, 0, 0, 0))
        self.assertEqual(self.obs, before)
        self.assertIsNone(self.solve([{42, 52}, {0}, {80, 90}] + [{0}] * 6))
        self.assertIsNone(self.solve([{42}, {0}, set()] + [{0}] * 6))

    def test_never_override_existing_amount_or_untrusted_pot(self):
        self.obs.fields["seat.1.bet"] = Field(47, .9)
        self.assertIsNone(self.solve())
        self.obs.fields["seat.1.bet"] = Field()
        self.obs.fields["pot.total"] = Field(142, .5)
        self.assertIsNone(self.solve())

    def test_skip_before_conversion(self):
        with patch.object(w, "_recover") as recover:
            self.obs.fields["pot.total"] = Field(10, .9)
            self.assertIsNone(w.display_wagers(self.obs, self.image))
            self.obs.fields["pot.total"] = Field(142, .9)
            for seat in range(1, 10):
                self.obs.fields[f"seat.{seat}.bet"] = Field(0, .9)
            self.assertIsNone(w.display_wagers(self.obs, self.image))
            recover.assert_not_called()

    def test_no_visible_digits_no_positive_bet(self):
        with patch.object(w, "table_geometry", return_value="compact"):
            self.assertIsNone(w.display_wagers(self.obs, self.image))
        region = np.zeros((22, 52, 3), dtype=np.uint8)
        self.assertEqual(w._options(region), {0})
        region[8:11, 12:15] = 225
        self.assertEqual(w._options(region), set())

    def test_view_rejects_mixed_frame_or_conflict(self):
        def reading(value):
            return dict(value=value, raw=dict(value=value, confidence=.79),
                        status="known", frame="one")
        self.obs = dict(status="ok", surface="table", current=True, frame="one",
                        table={"pot.total": reading(142), "pot.collected": reading(10)},
                        seats=[dict(bet=reading(None)) for _ in range(9)])
        self.assertEqual(self.solve(), (42, 0, 90, 0, 0, 0, 0, 0, 0))
        self.obs["money_conflict"] = "pot"
        self.assertIsNone(self.solve())
        self.obs["money_conflict"] = None
        self.obs["seats"][3]["bet"]["frame"] = "two"
        self.assertIsNone(self.solve())
