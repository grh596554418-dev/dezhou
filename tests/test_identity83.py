"""Desktop identity locks belong to one table and one confirmed occupant."""
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase

from poker_ai_pro.observation import Field, Observation
from poker_ai_pro.offline_review.identities import SeatIdentities, avatar_match


A=bytes(range(120)).hex()
B=bytes(reversed(range(120))).hex()
C=bytes([0,200]*60).hex()


class Identity83(TestCase):
    def setUp(self):
        directory=SimpleNamespace(path=Path("unused"),labels={"Alice":1,"Alias":1,"Bob":2},
            players={1:("Alice",21),2:("Bob",13)},
            search=lambda name: ((1,"Alice"),) if name=="A1ice" else ())
        self.model=SeatIdentities(directory,lock_until_restart=True)
        self.model.start_playback()

    def frame(self,index,name=None,face=A,*,occupied=True,room="A",source="capture",calibration="H5",
              surface="table",status="ok",ocr=False,other=False):
        fields={"surface":Field(surface,1),"table_id":Field(room,.95),
                "seat.2.occupied":Field(occupied,.95),
                "seat.2.name":Field(name,.78 if ocr else .95,reason="nickname_ocr" if ocr else "template"),
                "seat.2.avatar_signature":Field(face,.9)}
        if other:
            fields.update({"seat.3.occupied":Field(True,1),"seat.3.name":Field("Alice",.95),
                           "seat.3.avatar_signature":Field(B,.9)})
        self.model.update(Observation(str(index),source,index,calibration,fields,status))
        return self.model.rows()[1]

    def test_lobby_before_locked_path_and_automatic_reread(self):
        self.assertEqual(self.frame(1,"Alice").player,1)
        self.model.change(2,2)
        self.assertTrue(self.frame(2,room=None).manual)
        self.assertEqual(self.model.room,("capture","A","H5"))
        self.assertFalse(self.model.room_changed)
        row=self.frame(3,surface="lobby",status="lobby",room=None)
        self.assertEqual((row.player,row.name,row.raw),(None,None,None))
        self.assertFalse(self.model.playback_snapshot)
        self.assertTrue(self.model.room_changed)
        self.assertFalse(self.model.corrections)
        self.assertEqual(self.model.rescan_seats,set(range(1,10)))
        self.assertIsNone(self.frame(4,room="B").player)
        self.assertIn(2,self.model.rescan_seats)
        self.assertEqual(self.frame(5,"Bob",room="B").player,2)

    def test_confirmed_room_source_or_calibration_reset(self):
        for key,value in (("room","B"),("source","next"),("calibration","other")):
            with self.subTest(key=key):
                self.model.start_playback()
                self.frame(1,"Alice")
                self.model.change(2,2)
                self.assertIsNone(self.frame(2,**{key:value}).player)
                self.assertTrue(self.model.room_changed)
                self.assertNotIn(2,self.model.corrections)
                self.assertIn(2,self.model.rescan_seats)
                self.assertEqual(self.frame(3,"Bob",**{key:value}).name,"Bob")
                self.assertFalse(self.model.room_changed)

    def test_changed_face_quarantine_noise_and_stable_direct_replacement(self):
        self.frame(1,"Alice")
        self.model.change(2,2)
        row=self.frame(2,face=B)
        self.assertEqual((row.player,row.name,row.raw),(None,None,None))
        self.assertEqual(self.model.changed_seats,{2})
        self.assertFalse(self.model.can_edit(2))
        self.assertTrue(self.frame(3,face=A).manual)
        self.frame(4,face=B)
        self.frame(5,face=C)
        self.assertIn(2,self.model.corrections)
        self.assertIsNone(self.frame(6,face=C).player)
        self.assertNotIn(2,self.model.corrections)
        self.assertIn(2,self.model.rescan_seats)
        row=self.frame(7,"Alice",face=C)
        self.assertEqual((row.player,row.manual),(1,False))
        self.assertNotIn(2,self.model.rescan_seats)
        self.assertEqual(self.frame(8,face=C).player,1)
        self.assertFalse(self.model.changed_seats)

    def test_vacancy_replacement_and_fragile_ocr(self):
        self.frame(1,"Alice")
        self.model.change(2,2)
        self.assertIsNone(self.frame(2,occupied=False).player)
        self.assertTrue(self.frame(3,face=A).manual)
        self.frame(4,occupied=False)
        self.assertEqual(self.frame(5,occupied=False).status,"empty")
        self.assertFalse(self.model.can_edit(2))
        self.assertIsNone(self.frame(6,"Bob",face=B,ocr=True).player)
        self.assertIsNone(self.frame(6,"Bob",face=B,ocr=True).player)
        self.assertEqual(self.frame(7,"Bob",face=B,ocr=True).player,2)
        self.assertFalse(self.model.corrections)

    def test_ocr_exact_alias_and_name_only_replacement(self):
        self.assertIsNone(self.frame(1,"Alice",face=None,ocr=True).player)
        self.assertIsNone(self.frame(1,"Alice",face=None,ocr=True).player)
        self.assertEqual(self.frame(2,"Alice",face=None,ocr=True).player,1)
        self.assertEqual(self.frame(3,"Alias",face=None).player,1)
        self.assertIsNone(self.frame(4,"Bob",face=None).player)
        self.assertEqual(self.frame(5,"Bob",face=None).player,2)
        self.assertEqual(self.frame(6,face=None).player,2)

    def test_uncertain_and_similar_names_do_not_acquire_player(self):
        row=self.frame(1,"A1ice")
        self.assertEqual(row.status,"pending")
        self.assertIsNone(row.player)
        self.assertTrue(row.candidates)
        self.assertTrue(self.model.can_edit(2))
        self.model.change(2,1)
        self.assertEqual(self.model.rows()[1].name,"Alice")
        self.model.start_playback()
        self.assertIsNone(self.frame(2,"New",ocr=True).player)
        self.assertEqual(self.frame(3,"New",ocr=True).display,"New（0）")
        self.assertIsNone(self.frame(4,occupied=None,face=None).name)
        self.assertFalse(self.model.can_edit(2))
        row=self.frame(5,status="capture_failed",surface=None)
        self.assertEqual((row.name,row.raw,row.player),(None,None,None))
        self.assertEqual(self.frame(6).name,"New")

    def test_pending_reads_back_off_but_recover_duplicates_never_merge(self):
        requested=[]
        for i in range(1,80):
            self.assertIsNone(self.frame(i).player)
            if 2 in self.model.rescan_seats:
                requested.append(i)
        self.assertIn(1,requested)
        self.assertLess(len(requested),15)
        self.assertGreater(requested[-1],40)
        self.assertIsNone(avatar_match("invalid",A))
        self.assertIsNone(avatar_match("00"*120,A))
        self.assertEqual(self.frame(80,"Alice",other=True).status,"conflict")
        self.assertIsNone(self.model.rows()[2].player)
        self.model.change(2,2)
        self.assertEqual([row.player for row in self.model.rows()[1:3]],[2,1])
