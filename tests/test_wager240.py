from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
import numpy as np

from poker_ai_pro import wager240 as w
from poker_ai_pro.observation import Field


class ClippedStake240(TestCase):
    def setUp(self):
        self.frame = np.zeros((984,556,3),np.uint8)
        with np.load(Path(__file__).with_name("wager240.npz")) as crops:
            for i,box in enumerate(w.COMPACT_WAGERS):
                w.crop(self.frame,box)[:] = crops[str(i)]
        self.raw = {k:Field() for k in w.KEYS}
        self.raw.update({"pot.total":Field(948,.9), "pot.collected":Field(420,.9),
                         "hero.to_act":Field(True,.9),"hand.settlement_banner":Field(False,.9)})

    def test_complete_yellow_digits_and_unique_balance(self):
        w.retry(self.frame,w.H5_831,"compact",self.raw)
        self.assertEqual([self.raw[k].value for k in w.KEYS],[144,384,0,0,0,0,0,0,0])

    def test_no_overwrite_or_out_of_scope_frame(self):
        for key,value in (("seat.7.bet",0),("seat.1.bet",1),("pot.total",None),
                          ("pot.collected",None),("hero.to_act",False),
                          ("hand.settlement_banner",True),("pot.total",949),
                          ("pot.total",805)):
            with self.subTest(key=key,value=value):
                before = self.raw|{key:Field(value,.95)}
                fields = before.copy()
                w.retry(self.frame,w.H5_831,"compact",fields)
                self.assertEqual(fields,before)
        self.assertFalse(w.eligible(w.H5_831,"full",self.raw))
        self.assertFalse(w.eligible("other","compact",self.raw))

    def test_unsupported_amount_and_ambiguous_distribution(self):
        with patch.object(w,"match_digits",return_value=None):
            w.retry(self.frame,w.H5_831,"compact",self.raw)
            self.assertTrue(all(self.raw[k].value is None for k in w.KEYS))
        with patch.object(w,"_wager_candidates",side_effect=[{1},{384,527}]+[{0}]*7):
            w.retry(self.frame,w.H5_831,"compact",self.raw)
            self.assertTrue(all(self.raw[k].value is None for k in w.KEYS))
