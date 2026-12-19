from argparse import Namespace
from dataclasses import replace
import os
from unittest.mock import patch
import unittest

from poker_ai_pro.observation import Field, Observation
from poker_ai_pro.offline_review.observed_route import ObservedRoute
from poker_ai_pro.offline_review import demo
from poker_ai_pro.offline_review.panel import Panel, panel_payload
from poker_ai_pro.offline_review.review import review_frame
from poker_ai_pro.state import StateTracker


class HandBoundaryTests(unittest.TestCase):
    def frame(self, index, *, dealer=1, banner=False, turn=True, pot=36, board=(), chips=6):
        values = {"table_id": "test", "dealer": dealer, "hero.to_act": turn, "pot.total": pot,
                  "hand.settlement_banner": banner, "hero.1": "Td", "hero.2": "Ac"}
        values.update({f"board.{n}": card for n, card in enumerate((*board, *((False,)*(5-len(board)))), 1)})
        values.update({f"seat.{n}.bet": chips if n == 2 else 0 for n in range(1, 10)})
        return Observation(str(index), "source", index*100_000_000, "h5", {
            key: Field(value, .99) for key, value in values.items()})

    def test_previous_settlement_at_source_start_does_not_start_a_hand(self):
        tracker = StateTracker()
        for index in range(3):
            state = tracker.apply(self.frame(index, banner=True, pot=None))
            self.assertIsNone(state.hand_id)
        tracker.apply(self.frame(3, dealer=2))
        state = tracker.apply(self.frame(4, dealer=2))
        self.assertEqual(state.hand_id, "source:1")

    def test_buttons_disappearing_does_not_end_hand_and_next_hand_resets(self):
        tracker, route = StateTracker(), ObservedRoute()
        def apply(frame):
            state = tracker.apply(frame)
            route.update(frame, state)
            return state
        apply(self.frame(0))
        old = apply(self.frame(1))
        apply(self.frame(2, pot=48, chips=18))
        during = apply(self.frame(3, turn=False, pot=48, chips=18))
        self.assertEqual(during.hand_id, old.hand_id)
        self.assertTrue(any(row.kind == "raise" for row in route.actions))
        for i in (4, 5):
            frame = self.frame(i, banner=True, turn=False, pot=None)
            state = apply(frame)
            result = review_frame(frame, state, None, source_hash=None, index=i, received_ns=1, now_ns=2)
            payload = panel_payload(frame, state, result)
            self.assertIsNone(state.hand_id)
            self.assertEqual(payload["analysis"]["candidate_order"], ())
            self.assertEqual(payload["analysis"]["opponent_ranges"], ())
        apply(self.frame(6, dealer=2, chips=3))
        new = apply(self.frame(7, dealer=2, chips=3))
        self.assertNotEqual(new.hand_id, old.hand_id)
        self.assertEqual([row.amount for row in new.wager_evidence], [3])
        self.assertEqual([row.kind for row in route.actions], ["unknown"])

    def test_postflop_missing_card_retains_only_same_hand_evidence(self):
        tracker = StateTracker()
        tracker.apply(self.frame(0))
        old = tracker.apply(self.frame(1))
        board = ("2c","3d","4h")
        def modified(i, first, *, dealer=1, board=board):
            frame = self.frame(i, dealer=dealer, board=board)
            return replace(frame, fields={**frame.fields, "hero.1": Field(first,.99)})
        tracker.apply(modified(2,None))
        recovered = tracker.apply(modified(3,None))
        self.assertEqual(recovered.hand_id,old.hand_id)
        self.assertEqual(recovered.hero_cards,("Td","Ac"))
        conflict = tracker.apply(modified(4,"Jd"))
        self.assertIsNone(conflict.hero_cards)
        self.assertEqual(tracker.apply(modified(5,None)).hero_cards,("Td","Ac"))
        tracker.apply(modified(6,None,dealer=2,board=()))
        self.assertIsNone(tracker.apply(modified(7,None,dealer=2,board=())).hero_cards)

    def test_desktop_overlay_and_card_conflict_do_not_create_hand(self):
        tracker = StateTracker(require_table_id=False)
        def observed(index, *, dealer=1, hero="Td", surface="table", board=(), opening=True):
            frame = self.frame(index,dealer=dealer,board=board)
            return replace(frame,fields={**frame.fields, "table_id": Field(None,0),
                           "surface": Field(surface,.99), "hero.1": Field(hero,.99),
                           "pot.collected": Field(27,.99), "seat.3.bet": Field(3 if opening else 0,.99),
                           "pot.total": Field(36 if opening else 0,.99)})
        tracker.apply(observed(0))
        first = tracker.apply(observed(1))
        self.assertEqual(first.hand_start_kind,"opening")
        self.assertIsNone(tracker.apply(observed(2,hero="Qs")).hand_id)
        self.assertEqual(tracker.apply(observed(3)).hand_id,first.hand_id)
        board=("2c","3d","4h")
        tracker.apply(observed(4,board=board))
        self.assertEqual(tracker.apply(observed(5,board=board)).hand_id,first.hand_id)
        self.assertIsNone(tracker.apply(observed(6,surface=None)).hand_id)
        self.assertIsNone(tracker.apply(observed(7,dealer=4,board=board)).hand_id)
        self.assertEqual(tracker.apply(observed(8,board=board)).hand_id,first.hand_id)
        tracker.apply(observed(9,dealer=2))
        second=tracker.apply(observed(10,dealer=2))
        self.assertNotEqual(second.hand_id,first.hand_id)
        self.assertEqual(second.hand_start_kind,"opening")
        self.assertIsNone(tracker.apply(observed(11,surface="lobby")).hand_id)
        self.assertIsNone(tracker.apply(observed(12,hero=None,opening=False)).hand_id)
        tracker.apply(observed(13,board=board))
        self.assertEqual(tracker.apply(observed(14,board=board)).hand_start_kind,"takeover")

    @unittest.skipUnless(os.environ.get("POKER_TEST_TK") == "1", "requires a graphical Tk desktop")
    def test_widget_clears_previously_visible_range_and_advice_at_boundary(self):
        import tkinter as tk
        from PIL import Image

        root = tk.Tk()
        model = demo.scenario()
        model["range_model"] = True
        for branches in model["candidates"].values():
            for branch in branches:
                branch["hypothetical"] = True
        panel = Panel(root, Namespace(demo=True, identity_db=None), model, "synthetic")
        self.addCleanup(panel.close)
        panel.frames = ((i, i*100_000_000, Image.new("RGB", (831, 1475)), "demo", "synthetic")
                        for i in range(6))
        root.update()
        old_frames = [demo.observation(i, i*100_000_000) for i in range(2)]
        terminal = [replace(old_frames[1], frame_id=f"demo:{i}", capture_ns=i*100_000_000,
                            fields=old_frames[1].fields | {"hand.settlement_banner": Field(True, .99),
                                                           "hero.to_act": Field(False, .99),
                                                           "pot.total": Field(None, 0)})
                    for i in (2, 3)]
        opening = [replace(self.frame(i, dealer=2, chips=3),
                           source_id="demo", frame_id=f"demo:{i}", calibration_id="synthetic",
                           fields=self.frame(i, dealer=2, chips=3).fields | {"table_id": Field("SYNTHETIC", .99)})
                   for i in (4, 5)]
        with patch.object(demo, "observation", side_effect=old_frames+terminal+opening):
            self.assertTrue(panel.advance())
            self.assertTrue(panel.advance())
            self.assertTrue(panel.latest["analysis"]["ranking_visible"])
            self.assertTrue(panel.latest["analysis"]["opponent_ranges"])
            old_hand = panel.latest["status"]["hand"]
            self.assertTrue(panel.advance())
            self.assertFalse(panel.latest["analysis"]["ranking_visible"])
            self.assertEqual(panel.latest["analysis"]["opponent_ranges"], ())
            for _ in range(3):
                self.assertTrue(panel.advance())
            self.assertNotEqual(panel.latest["status"]["hand"], old_hand)
            self.assertFalse(panel.latest["analysis"]["ranking_visible"])
            self.assertEqual([r.amount for r in panel.latest["ledger"]["confirmed_wager_evidence"]], [3])
            self.assertFalse(any(row.kind != "unknown" for row in panel.latest["analysis"]["action_route"]))
