"""The live panel consumes the same caption the user can correct."""
from time import perf_counter_ns
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from poker_ai_pro.observation import Field
from poker_ai_pro.offline_review import panel
from poker_ai_pro.offline_review.identities import HistoryDirectory, SeatIdentities
from tests.test_panel83 import frame


class PanelNames216(TestCase):
    def setUp(self):
        directory = HistoryDirectory(None)
        directory.players = {1:("North",30),2:("South",8)}
        directory.labels = {"North":1,"South":2}
        self.ids = SeatIdentities(directory,lock_until_restart=True,panel_names=True)
        self.ids.start_playback()
        self.observation = frame(1,name="North")
        self.ids.update(self.observation)

    def test_low_confidence_or_hidden_does_not_withdraw_profile(self):
        for i, name in enumerate(("South", None,"South"),2):
            reading = frame(i,name=name,face=None)
            if name and i==4:
                reading.fields["seat.3.name"] = Field(name,.31)
            self.ids.update(reading)
            self.assertEqual(self.ids.display_labels()[2],"North（30手）")
            self.assertEqual(self.ids.panel_rows216()[2].player,1)
            self.assertFalse(self.ids.changed_seats)
        self.assertIsNone(self.ids.rows()[2].player)  # recording is independent
        token = self.ids.edit_token198(3)
        self.ids.change(3,2,token198=token)
        self.assertEqual(self.ids.panel_rows216()[2].player,2)
        self.ids.undo(3,token198=token)
        self.assertEqual(self.ids.panel_rows216()[2].player,1)

    def test_same_name_does_not_merge_or_delete_seats(self):
        second = frame(2,name="North")
        second.fields["seat.2.occupied"] = Field(True,.95)
        second.fields["seat.2.name"] = Field("North",.95)
        self.ids.update(second)
        self.assertEqual([r.player for r in self.ids.panel_rows216()[1:3]],[1,1])
        self.assertEqual(self.ids.display_labels()[1:3],("North（30手）",)*2)
        self.assertEqual(self.ids.rows()[1].status,"conflict")

    def test_caption_mismatch_without_portrait_cannot_reseat(self):
        self.ids.start_playback()
        for i,name in enumerate(("North","South","South","South"),1):
            read = frame(i,name=name,face=None)
            read.fields["table_id"] = Field("101010",.99)
            self.ids.update(read)
        self.assertEqual(self.ids.panel_rows216()[2].player,1)
        self.assertFalse(self.ids.transitions)
        next_table = frame(5,name="South",face=None,room="other")
        next_table.fields["table_id"] = Field("other",.99)
        self.ids.update(next_table)
        self.assertIsNone(self.ids.panel_rows216()[2].player)
        for i in range(6,10):
            next_table = frame(i,name="South",face=None,room="other")
            next_table.fields["table_id"] = Field("other",.99)
            self.ids.update(next_table)
        self.assertEqual(self.ids.panel_rows216()[2].player,2)

    def setup_panel(self,folded=False):
        p = self.p = panel.Panel.__new__(panel.Panel)
        p.identities = self.ids
        p.desktop = p.playing = p.training_advice = True
        p.readouts,p.g54,p.g54_prefix,p.footer = Mock(),Mock(),Mock(),Mock()
        p.readouts.hand_positions.update.return_value = {1:"BTN",3:"BB",4:"SB"}
        p.g54_prefix.actions.return_value = [SimpleNamespace(seat=3,kind="fold")] if folded else []
        p.g54.evaluate.return_value = {"decision_status":"test"}
        p.tracker = Mock()
        p.check_fast90,p.clear_training,p.expire_formal,p.show_training_frame = Mock(),Mock(),Mock(),Mock()
        p.training_frame = (1,"path",perf_counter_ns()+2_000_000_000)
        p.review_input = self.observation,SimpleNamespace(hand_id="A"),1,(831,1475)
        p.g54_input = "1","source",1,"path","scope"
        patcher = patch.object(panel,"table_readings",return_value={})
        patcher.start()
        self.addCleanup(patcher.stop)
        p.g54_recommendation(*p.review_input[:2],*p.g54_input[1:])

    def test_folded_edit_just_updates_caption(self):
        self.setup_panel(folded=True)
        self.ids.change(3,2)
        self.p.refresh_identity()
        self.assertEqual(self.p.g54.evaluate.call_count,1)
        self.p.clear_training.assert_not_called()
        self.p.show_training_frame.assert_not_called()
        self.assertEqual(self.p.readouts.refresh_edit198.call_args.args[0][2],"South（8手）")

    def test_active_edit_switches_model_once_at_original_expiry(self):
        self.setup_panel()
        p = self.p
        self.ids.change(3,2)
        p.refresh_identity()
        p.refresh_identity()
        self.assertEqual(p.g54.evaluate.call_count,2)
        self.assertEqual(p.g54.evaluate.call_args.kwargs["identities"][2].player,2)
        p.show_training_frame.assert_called_once_with(*p.training_frame)
        p.tracker.dynamic164.observe.assert_not_called()

    def test_expired_or_failed_edit_does_not_leave_old_advice(self):
        self.setup_panel()
        self.ids.change(3,2)
        self.p.g54.evaluate.side_effect = ValueError("no profile")
        with self.assertRaises(ValueError):
            self.p.refresh_identity()
        self.p.clear_training.assert_called_once()
        self.p.training_frame = (1,"path",0)
        self.p.refresh_identity()
        self.assertEqual(self.p.clear_training.call_count,2)
        self.p.show_training_frame.assert_not_called()
