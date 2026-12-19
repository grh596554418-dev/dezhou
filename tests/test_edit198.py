"""Live correction follows an occupant, not a transient recommendation frame."""
from unittest import TestCase
from unittest.mock import Mock, patch

from poker_ai_pro.offline_review import panel
from tests import test_identity_lock161 as locked, test_identity83 as classic, test_view161 as view


class Edit198(TestCase):
    def setUp(self):
        case = locked.TestIdentityLock161()
        case.setUp()
        self.show = case.show
        self.seats = case.seats

    def test_held_label_correctable_without_profile_or_history_leak(self):
        seats = self.seats
        self.show(1, "甲")
        self.show(2, "弃牌", face=locked.B, action="fold")
        self.assertFalse(seats.can_edit(2))
        with self.assertRaises(ValueError):
            seats.change(2,2)
        token = seats.edit_token198(2)
        self.assertIsNotNone(token)
        self.show(3, face=None, action="fold")
        seats.change(2,2,token198=token)
        self.assertEqual(seats.display_labels()[1],"乙（3手）")
        self.assertIsNone(seats.rows()[1].name)
        self.assertIsNone(panel.recording_identities(seats.rows())[1].name)
        self.assertIsNone(panel.engine_identities(seats.rows())[1].player)
        self.assertTrue(self.show(4).manual)
        seats.undo(2,token198=token)
        self.assertEqual(seats.display_labels()[1],"甲（9手）")

    def test_first_covered_frame_local_caption_without_anchor(self):
        seats = self.seats
        self.show(1, "加注", face=None, action="raise")
        self.assertNotIn(2,seats.anchors)
        self.assertIsNone(seats.edit_token198(1))
        token = seats.edit_token198(2)
        self.assertIsNotNone(token)
        seats.change(2,2,token198=token)
        self.assertNotIn(2,seats.anchors)
        self.assertFalse(seats.can_edit(2))
        self.assertEqual(seats.display_labels()[1],"乙（3手）")
        self.assertIsNone(self.show(2,face=None).player)
        self.assertEqual(self.show(3,"乙").player,2)

    def test_room_lobby_restart_and_reseat_reject_old_submission(self):
        seats = self.seats
        for change in ("lobby","restart","vacancy","room"):
            with self.subTest(event=change):
                seats.start_playback()
                self.show(1, "甲")
                token = seats.edit_token198(2)
                self.assertFalse(seats.valid_edit198(4,token))
                if change=="lobby":
                    self.show(2,surface="lobby")
                elif change=="restart":
                    seats.start_playback()
                elif change=="room":
                    self.show(2,room="B")
                else:
                    for i in (2,3):
                        self.show(i, occupied=False)
                        self.assertFalse(seats.can_correct198(2))
                self.show(4,"甲")
                self.show(5,"甲")
                self.assertTrue(seats.can_correct198(2))
                self.assertFalse(seats.valid_edit198(2,token))
                with self.assertRaises(ValueError):
                    seats.change(2,2,token198=token)
                with self.assertRaises(ValueError):
                    seats.undo(2,token198=token)

    def test_portrait_motion_keeps_entry_while_confirmed_replacement_invalidates(self):
        case = classic.Identity83()
        case.setUp()
        case.frame(1,"Alice")
        token = case.model.edit_token198(2)
        case.frame(2,"Bob",face=classic.B)
        self.assertTrue(case.model.can_correct198(2))
        case.model.change(2,1,token198=token)
        self.assertIsNone(case.model.rows()[1].name)
        case.frame(3,"Bob",face=classic.B)
        self.assertFalse(case.model.corrections)
        self.assertTrue(case.model.can_correct198(2))
        self.assertFalse(case.model.valid_edit198(2,token))
        self.assertEqual(case.model.rows()[1].name,"Bob")

    def test_no_table_id_in_covered_opening_and_presence_without_a_portrait(self):
        # 230152_6aa68c2d starts with occupied seat 2 under an action ribbon.
        self.show(0, "弃牌", face=locked.A, room=None, action="fold")
        self.assertNotIn(2,self.seats.anchors)
        token = self.seats.edit_token198(2)
        self.assertIsNotNone(token)
        self.show(1, face=locked.B, room=None, action="fold")
        self.seats.change(2,2,token198=token)
        self.assertEqual(self.seats.display_labels()[1],"乙（3手）")
        self.assertIsNone(self.seats.rows()[1].player)
        self.show(2, room=None, occupied=False)
        self.assertFalse(self.seats.valid_edit198(2,token))

    def test_live_popup_without_review_leaves_capture_and_numbers_alone(self):
        fixture = view.View161()
        fixture.setUp()
        ui = fixture.panel
        ui.root = Mock()
        ui.play_callback = object()
        before = ui.play_callback
        ui.review_input = ui.latest = None
        ui.enable187()
        ui.readouts.refresh_edit198(ui.identities.display_labels(),ui.can_correct198)
        fixture.button.configure.assert_called_with(state="normal")
        fixture.cells[2].set("87")
        with patch.object(panel,"edit_player") as dialog:
            ui.correct_player(9)
            args, kwargs = dialog.call_args
            self.assertEqual((args[2],kwargs["display_seat"]),(9,2))
            token = kwargs["token198"]
            fixture.frame(2)
            ui.identities.change(9,2,token198=token)
            args[3]()
            self.assertEqual(fixture.cells[0].get(),"Bob（8手）")
            self.assertEqual(fixture.cells[2].get(),"87")
            self.assertIsNone(ui.latest)
            self.assertIsNone(ui.review_input)
            self.assertIs(ui.play_callback,before)
            ui.root.after_cancel.assert_not_called()
            ui.playing = False
            self.assertFalse(ui.identities.valid_edit198(9,token))
            ui.correct_player(9)
            dialog.assert_called_once()
