"""The hero's stack can remain when their avatar disappears before controls."""

from unittest import TestCase
import numpy as np

from poker_ai_pro.hero60 import KEY, COVERED, mark
from poker_ai_pro.observation import Field
from poker_ai_pro.vision import h5_squid_readings, compact_bottom_avatar_visible


class Avatar101(TestCase):
    def test_visible_stack_and_cards_cannot_identify_an_absent_avatar_badge(self):
        for turn in (None,False):
            frame=np.full((984,556,3),(83,109,1),dtype=np.uint8)
            frame[746:794,232:275]=246
            frame[746:794,282:325]=246
            fields={f"seat.{i}.occupied":Field(True,.9,reason="stack_visible") for i in range(1,10)}
            fields["hero.to_act"]=Field(turn,.9)
            self.assertFalse(compact_bottom_avatar_visible(frame))
            h5_squid_readings(frame,Field,fields,"compact")
            mark(frame,fields,"compact",Field)
            self.assertIsNone(fields[KEY].value)
            self.assertEqual(fields[KEY].reason,"bottom_avatar_unconfirmed")
            self.assertNotEqual(fields[KEY].reason,COVERED)
            self.assertEqual(fields["squid.seat.2"].value,"absent")

    def test_control_and_direct_badge_rules_unchanged(self):
        frame=np.full((984,556,3),(83,109,1),dtype=np.uint8)
        fields={KEY:Field("present",.88,reason="exposed_squid_head")}
        mark(frame,fields,"compact",Field)
        self.assertEqual(fields[KEY].value,"present")
        fields["hero.to_act"]=Field(True,.9)
        mark(frame,fields,"compact",Field)
        self.assertEqual(fields[KEY].reason,COVERED)
        frame[691:717,264:278]=25
        frame[691:717,278:292]=175
        self.assertTrue(compact_bottom_avatar_visible(frame))
        fields["hero.to_act"]=Field(False,.9)
        mark(frame,fields,"compact",Field)
        self.assertEqual(fields[KEY].value,"absent")
        self.assertEqual(fields[KEY].reason,"visible_bottom_avatar_badge")
