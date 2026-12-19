from unittest import TestCase
from dataclasses import replace
from poker_ai_pro.observation import Field
from poker_ai_pro.offline_review.identities import SeatIdentities,HistoryDirectory
from tests.test_panel83 import frame, OTHER


class Nickname260(TestCase):
    def setUp(self):
        directory = HistoryDirectory(None)
        directory.players = {1:("North",30),2:("South",8)}
        directory.labels = {"North":1,"South":2}
        self.ids = SeatIdentities(directory,lock_until_restart=True,panel_names=True)
        self.ids.start_playback()
        self.ids.update(frame(1,name="North"))

    def empty(self,i,stack=None):
        o=frame(i,face=None)
        o.fields["seat.3.occupied"]=Field(False,.85,reason="empty_seat_icon")
        o.fields["seat.3.stack"]=Field(stack,.92)
        self.ids.update(o)

    def test_avatar_and_ocr_drift_through_edit_and_resume(self):
        ids=self.ids
        generation=ids.occupant_generation[3]
        for i in range(2,40):
            if i==18:
                ids.change(3,2,token198=ids.edit_token198(3))
            if i==21:
                ids.start_playback(resume=True)
            o=frame(i,name="South" if i<18 else "North",face=OTHER)
            o.fields["seat.3.nickname_signature"]=Field(OTHER,.99)
            ids.update(o)
            self.assertEqual(ids.panel_rows216()[2].player,1 if i<18 else 2)
            self.assertNotIn(3,ids.unlocked260())
            self.assertEqual(ids.occupant_generation[3],generation)
        ids.undo(3,token198=ids.edit_token198(3))
        self.assertEqual(ids.panel_rows216()[2].player,1)

    def test_sustained_vacancy_then_correct_new_arrival(self):
        ids=self.ids
        old=ids.edit_token198(3)
        for i in range(2,9):
            self.empty(i,0)
        self.empty(9)
        self.empty(10)
        self.assertEqual(ids.panel_rows216()[2].player,1)
        ids.update(frame(11,name="South"))
        self.assertTrue(ids.valid_edit198(3,old))
        for i in range(12,17):
            self.empty(i)
        self.assertEqual(ids.panel_rows216()[2].status,"empty")
        ids.update(frame(17,name="South"))
        self.assertFalse(ids.valid_edit198(3,old))
        ids.change(3,1,token198=ids.edit_token198(3))
        ids.update(frame(18,name="South",face=OTHER))
        self.assertTrue(ids.panel_rows216()[2].manual)
        ids.undo(3,token198=ids.edit_token198(3))
        self.assertEqual(ids.panel_rows216()[2].player,2)

    def test_missing_first_read_and_lobby(self):
        ids=self.ids
        ids.start_playback()
        ids.update(frame(1))
        self.assertIn(3,ids.unlocked260())
        ids.update(frame(2,name="North",face=OTHER))
        self.assertEqual(ids.panel_rows216()[2].player,1)
        for i in range(3,10):
            o=frame(i,name="South")
            if i!=4:
                o.fields["surface"]=Field("lobby",.95)
            ids.update(o)
            if i==4:
                self.assertEqual(ids.panel_rows216()[2].player,1)
        self.assertFalse(ids.anchors)

    def test_quarantined_labels_are_display_only(self):
        ids=self.ids
        def update(i,table,source="desktop",calibration="h5"):
            o=replace(frame(i,name="North"),source_id=source,calibration_id=calibration)
            o.fields["table_id"]=Field(table,.99)
            ids.update(o)
        update(2,"A")
        ids.change(3,2,token198=ids.edit_token198(3))
        labels=ids.display_labels()
        def isolated():
            self.assertEqual(ids.display_labels(),labels)
            self.assertIsNone(ids.rows()[2].player)
            self.assertIsNone(ids.panel_rows216()[2].player)
            self.assertFalse(ids.can_correct198(3))
            self.assertFalse(ids.can_edit(3))
        ids.start_playback(resume=True)
        isolated()
        for i in range(3,10):
            update(i,"A","other","new")
            self.assertEqual(ids.panel_rows216()[2].player,2)
        for i in range(10,17):
            update(i,None)
            isolated()
        update(17,"B")
        isolated()
        update(18,"A")
        self.assertEqual(ids.panel_rows216()[2].player,2)
        self.assertTrue(ids.can_correct198(3))
