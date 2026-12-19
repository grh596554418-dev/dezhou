from pathlib import Path
from unittest import TestCase
import numpy as np
from poker_ai_pro.h5_831 import board_suit239
from poker_ai_pro.state import StateTracker
from tests.test_lock219 import obs
from tests import test_round218


class FixedFacts239(TestCase):
    def test_overlay_needs_corroboration(self):
        with np.load(Path(__file__).with_name("suits239.npz")) as crops:
            for key, expected in (("4-1029","s"),("19-198","d")):
                card = crops[key]
                self.assertEqual(board_suit239(card),expected)
                card[32:59,5:40] = (46,45,180)
                self.assertIsNone(board_suit239(card))
                card[3:30,3:30] = (46,45,180)
                self.assertEqual(board_suit239(card),"h")

    def test_dealer_cannot_silently_switch_on_existing_board(self):
        t = StateTracker(require_table_id=False,panel_folds=True,game="classic-squid",ante=3)
        board = ("2s","4c","Ad")
        for n in (1,2):
            t.apply(obs(n))
        for n in (3,4):
            s = t.apply(obs(n,board))
        self.assertEqual(s.status,"ok")
        recovered = t.apply(obs(5,board,("dealer","board.3")))
        self.assertEqual((recovered.dealer,recovered.visible_cards),(s.dealer,board))
        self.assertEqual(t.apply(obs(6,board,dealer=8)).status,"dealer_change_with_board")
        self.assertEqual(t.apply(obs(7,board)).hand_id,s.hand_id)

    def test_missing_badge_and_positive_conflict_are_distinct(self):
        fixture = test_round218.Round218()
        fixture.setUp()
        lock = fixture.read(unknown=(3,))
        self.assertEqual(lock["locks218"]["owners"],{"3":"present"})
        self.assertEqual(fixture.read(held=(4,))["status"],"blocked")
        self.assertNotIn("locks218",fixture.read(unknown=(3,)))
        fixture.setUp()
        fixture.f.ids.occupant_generation[3]+=1
        self.assertNotIn("locks218",fixture.read(unknown=(3,)))
