"""A positive presence signal immediately enables local edits after a vacancy."""
from unittest import TestCase
from tests import test_identity_lock161 as locked


class Edit199(TestCase):
    def setUp(self):
        case = locked.TestIdentityLock161()
        case.setUp()
        self.show, self.seats = case.show, case.seats
        self.show(1, "甲")
        self.show(2, occupied=False)
        self.show(3, occupied=False)
        self.assertFalse(self.seats.can_correct198(2))

    def test_waiting_for_approval_or_buyin_does_not_publish_history(self):
        s = self.seats
        self.show(4, "等待审核", stack=0)
        token = s.edit_token198(2)
        self.assertIsNotNone(token)
        s.change(2,2,token198=token)
        for i in range(5,18):
            self.show(i,stack=0)
            self.assertTrue(s.can_correct198(2))
            self.assertFalse(s.can_edit(2))
            self.assertEqual(s.display_labels()[1],"乙（3手）")
            self.assertIsNone(s.rows()[1].player)
            self.assertNotIn(2,s.corrections)
        self.show(18,face=locked.B,stack=2400)
        self.assertTrue(s.valid_edit198(2,token))
        self.assertIsNone(s.rows()[1].player)
        self.show(19,face=locked.B,stack=2400)
        self.assertTrue(s.valid_edit198(2,token))
        self.assertEqual(s.rows()[1].player,2)

    def test_first_funded_frame_and_dialog_survive_normal_confirmation(self):
        s = self.seats
        self.show(4,stack=1200)
        token = s.edit_token198(2)
        self.assertIsNotNone(token)
        self.show(5,stack=1200)
        s.change(2,2,token198=token)
        self.assertEqual(s.rows()[1].player,2)

    def test_cancelled_arrival_rejects_dialog_and_drops_local_choice(self):
        s = self.seats
        self.show(4,stack=0)
        token = s.edit_token198(2)
        s.change(2,2,token198=token)
        s.undo(2,token198=token)
        self.assertNotIn("乙",s.display_labels()[1])
        s.change(2,2,token198=token)
        self.show(5,occupied=False)
        self.assertFalse(s.can_correct198(2))
        self.assertEqual(s.display_labels()[1],"空座")
        self.show(6,stack=0)
        with self.assertRaises(ValueError):
            s.change(2,2,token198=token)
        self.show(7,face=locked.B)
        self.show(8,face=locked.B)
        self.assertIsNone(s.rows()[1].player)

    def test_two_different_clean_faces_do_not_share_a_pending_choice(self):
        s = self.seats
        self.show(4,face=locked.A)
        token = s.edit_token198(2)
        s.change(2,2,token198=token)
        self.show(5,face=locked.B)
        self.assertFalse(s.valid_edit198(2,token))
        self.show(6,face=locked.B)
        self.assertFalse(s.rows()[1].manual)
