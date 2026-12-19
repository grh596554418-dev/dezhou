from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from poker_ai_pro.calibration import Calibration, CalibrationError
from poker_ai_pro.inspection import inspect, offline_frames
from poker_ai_pro.observation import Field, Observation
from poker_ai_pro.state import StateTracker


def observation(t, *, table="123456", dealer=4, board=(), hero=("Ah", "4h"), pot=36):
    fields = {"table_id": Field(table, .95), "dealer": Field(dealer, .95),
              "pot.total": Field(pot, .95)}
    for index, card in enumerate(board+(False,)*(5-len(board)), 1):
        fields[f"board.{index}"] = Field(card, .95)
    for index, card in enumerate(hero, 1):
        fields[f"hero.{index}"] = Field(card, .95)
    for index in range(1, 10):
        fields[f"seat.{index}.occupied"] = Field(True, .95)
        fields[f"seat.{index}.bet"] = Field(0, .95)
    return Observation(f"frame-{t}", "video", t, "h5", fields)


class StageOneTests(unittest.TestCase):
    def test_portrait_and_explicit_crop_project_rois(self):
        cal = Calibration.from_size("legacy-h5-full", 940, 1640, (20, 20, 900, 1600))
        self.assertEqual(cal.roi((0, 0, 556, 984)), (20, 20, 920, 1620))
        for layout, w, h, rect in [("native-ldplayer", 900, 1600, None),
                                   ("legacy-h5-full", 1600, 900, None),
                                   ("legacy-h5-full", 900, 1600, (1, 0, 900, 1600))]:
            with self.subTest(layout=layout,w=w), self.assertRaises(CalibrationError):
                Calibration.from_size(layout,w,h,rect)

    def test_wait_for_two_then_advance_street_without_changing_hand(self):
        state = StateTracker()
        self.assertEqual(state.apply(observation(1)).status,"awaiting_confirmation")
        first = state.apply(observation(2))
        self.assertEqual(first.street,"preflop")
        flop = ("Ks","7c","3d")
        pending = state.apply(observation(3,board=flop,pot=42))
        self.assertIsNone(pending.pot)
        self.assertIsNone(pending.visible_cards)
        confirmed = state.apply(observation(4,board=flop,pot=42))
        self.assertEqual((confirmed.hand_id, confirmed.street, confirmed.pot),(first.hand_id,"flop",42))

    def test_current_occlusion_never_borrows_cleared_money_or_cards(self):
        state = StateTracker()
        state.apply(observation(1))
        clear = observation(2)
        clear.fields["squid.remaining"] = Field(3, .90)
        clear.fields["squid.seat.1"] = Field("present", .90)
        self.assertEqual(state.apply(clear).pot,36)
        self.assertEqual(state.state.squid_remaining,3)
        current = state.apply(observation(3,hero=(None,None),pot=None))
        self.assertIsNone(current.hero_cards)
        self.assertIsNone(current.pot)
        self.assertIsNone(current.contributions)
        self.assertIsNone(current.squid_remaining)
        self.assertIsNone(current.squid_owners[0])
        o = observation(4)
        o.fields["board.2"] = Field("7d", .5)
        current = state.apply(o)
        self.assertEqual(current.status,"key_field_unconfirmed")
        self.assertIsNone(current.visible_cards)

    def test_room_change_and_new_deal_clear_previous_state(self):
        state = StateTracker()
        state.apply(observation(1))
        first = state.apply(observation(2))
        pending = state.apply(observation(3,table="654321",dealer=6))
        self.assertIsNone(pending.hand_id)
        second = state.apply(observation(4,table="654321",dealer=6))
        self.assertNotEqual(first.hand_id, second.hand_id)
        self.assertEqual(second.table_id,"654321")
        state.apply(observation(5,table="654321",dealer=7,hero=("Ks","Jc")))
        third = state.apply(observation(6,table="654321",dealer=7,hero=("Ks","Jc")))
        self.assertNotEqual(second.hand_id, third.hand_id)

    def test_action_state_is_current_and_bound_to_confirmed_table(self):
        tracker = StateTracker()
        for t, flag in ((1, False), (2, True), (3, False), (4, True), (5, None), (6, True)):
            frame = observation(t)
            frame.fields["hero.to_act"] = Field(flag, .90 if flag is not None else 0)
            state = tracker.apply(frame)
            self.assertIs(state.hero_to_act, None if t == 1 else flag)

        frame = observation(7, table="654321")
        frame.fields["hero.to_act"] = Field(True, .90)
        switched = tracker.apply(frame)
        self.assertEqual(switched.status, "awaiting_confirmation")
        self.assertIsNone(switched.hero_to_act)
        self.assertIsNone(switched.hand_id)

        frame = observation(8, table="654321")
        self.assertIsNone(tracker.apply(frame).hero_to_act)
        frame = observation(9, table="654321")
        frame.fields["hero.to_act"] = Field(True, .90)
        self.assertIs(tracker.apply(frame).hero_to_act, True)

        blocked = tracker.apply(replace(observation(10), status="layout_mismatch"))
        self.assertIsNone(blocked.hero_to_act)
        self.assertIsNone(blocked.hand_id)

    def test_out_of_order_expiry_and_gap(self):
        tracker = StateTracker(ttl_ns=10)
        tracker.apply(observation(1))
        active = tracker.apply(observation(2))
        self.assertEqual(tracker.apply(observation(1,pot=999),now_ns=3),active)
        self.assertEqual(tracker.snapshot(12).status,"expired")
        self.assertIsNone(tracker.snapshot(13).pot)
        self.assertEqual(tracker.apply(observation(22),now_ns=22).status,"awaiting_confirmation")
        self.assertEqual(tracker.apply(observation(23),now_ns=33).status,"expired")

    def test_bad_layout_and_partial_board_clear_previous_state(self):
        tracker = StateTracker()
        tracker.apply(observation(1))
        tracker.apply(observation(2))
        self.assertEqual(tracker.apply(observation(3,board=("3d",))).status,"board_in_transition")
        invalid = replace(observation(4),status="layout_mismatch")
        self.assertIsNone(tracker.apply(invalid).table_id)

    def test_same_dealer_board_reset_requires_two_frames(self):
        tracker = StateTracker()
        flop = ("Ah","Td","2s")
        tracker.apply(observation(1,board=flop,hero=("Jc","Jd")))
        first = tracker.apply(observation(2,board=flop,hero=("Jc","Jd")))
        self.assertEqual(first.street,"flop")
        self.assertIsNone(tracker.apply(observation(3,hero=("Ks","Qd"))).hand_id)
        self.assertNotEqual(tracker.apply(observation(4,hero=("Ks","Qd"))).hand_id,first.hand_id)

    def test_png_directory_positions_and_layout_rejection(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            with Image.new("RGB",(900,1600),(160,40,40)) as image:
                for index in range(3):
                    image.save(path/f"{index}.png")
            self.assertEqual([row[0] for row in offline_frames(path,0,2)],[0,2])
            records = []
            result = inspect(path,layout="legacy-h5-full",content_rect=None, templates=None,
                             tesseract=None,start=0,step=1,limit=1,emit=records.append)
            self.assertEqual(result,2)
            self.assertEqual(records[0]["status"],"layout_mismatch")
            self.assertIsNone(records[0]["state"]["pot"])
            self.assertEqual(records[-1]["state"]["status"],"end")
