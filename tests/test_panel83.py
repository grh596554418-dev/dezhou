"""Training seat signals remain independent from the ledger's optional table number."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from poker_ai_pro.live_g54 import LivePrefix
from poker_ai_pro.observation import Observation,Field
from poker_ai_pro.offline_review import panel
from poker_ai_pro.offline_review.identities import HistoryDirectory, SeatIdentity, SeatIdentities
from poker_ai_pro.offline_review.readouts import HandPositions, StableReadings


FACE = bytes(range(120)).hex()
OTHER = bytes(reversed(range(120))).hex()


def frame(i,room="101010",name=None,face=FACE,*,ocr=False):
    fields = {"surface":Field("table",.99),"seat.3.occupied":Field(True,.99),
              "seat.3.avatar_signature":Field(face,.92)}
    if room:
        fields["identity.table_id"]=Field(room,.9)
    if name:
        fields["seat.3.name"]=Field(name,.78 if ocr else .91,
                                     reason="nickname_ocr" if ocr else "centered_nickname_template")
    return Observation(str(i),"desktop",i*500_000_000,"h5",fields)


class Panel83(TestCase):
    def setUp(self):
        view = self.v = panel.Panel.__new__(panel.Panel)
        directory = HistoryDirectory(None)
        directory.players = {1:("North",30),2:("South",8)}
        directory.labels = {"North":1,"South":2}
        view.identities = SeatIdentities(directory,lock_until_restart=True)
        view.identities.start_playback()
        view.desktop = True
        view.vision = SimpleNamespace(nickname_ocr=True,nickname_seats=set(range(1,10)))
        view.tracker = Mock()
        view.readouts = SimpleNamespace(stable=StableReadings(),hand_positions=HandPositions(3))
        view.g54 = Mock(blinds=(3,6))
        view.g54_prefix = LivePrefix()
        view.observed_route = panel.ObservedRoute()
        view.clear_training = Mock()

    def test_identity_room_not_forwarded_to_ledger_and_occlusion_keeps_same_hand(self):
        v=self.v
        source=frame(1,name="North")
        ledger=v.update_identities(source)
        self.assertNotIn("identity.table_id",ledger.fields)
        self.assertNotIn("table_id",ledger.fields)
        self.assertIn("identity.table_id",source.fields)
        v.observed_route.hand=v.g54_prefix.hand=v.readouts.hand_positions.hand="H"
        v.readouts.stable.accepted[3,"bet"]=12
        v.g54_input=v.review_input="old"
        v.clear_training.reset_mock()
        v.g54.reset_profiles.reset_mock()
        v.update_identities(frame(2,room=None))
        self.assertEqual(v.observed_route.hand,"H")
        self.assertEqual(v.identities.rows()[2].player,1)
        v.clear_training.assert_not_called()
        v.update_identities(frame(3,room="202020"))
        self.assertEqual(v.identities.room[1],"202020")
        self.assertIsNone(v.identities.rows()[2].player)
        self.assertIn(3,v.vision.nickname_seats)
        v.clear_training.assert_called_once()
        v.g54.reset_profiles.assert_called_once()
        v.tracker.invalidate.assert_called_once()
        self.assertIsNone(v.review_input)
        self.assertIsNone(v.g54_input)
        self.assertIsNone(v.g54_prefix.hand)
        self.assertIsNone(v.observed_route.hand)
        self.assertFalse(v.readouts.stable.accepted)
        self.assertIsNone(v.readouts.hand_positions.hand)

    def test_no_empty_seat_intervening_replacement_rescans_without_resetting_hand(self):
        v=self.v
        v.update_identities(frame(1,name="North"))
        v.clear_training.reset_mock()
        v.observed_route.hand="same"
        v.readouts.stable.accepted.update({(3,"stack"):42,(4,"stack"):63})
        v.update_identities(frame(2,face=OTHER))
        self.assertIsNone(panel.engine_identities(v.identities.rows())[2].player)
        self.assertIsNone(panel.recording_identities(v.identities.rows())[2].raw)
        self.assertNotIn((3,"stack"),v.readouts.stable.accepted)
        self.assertEqual(v.readouts.stable.accepted[4,"stack"],63)
        v.clear_training.assert_called_once()
        v.update_identities(frame(3,face=OTHER))
        self.assertIn(3,v.vision.nickname_seats)
        v.update_identities(frame(4,name="South",face=OTHER,ocr=True))
        self.assertIsNone(panel.engine_identities(v.identities.rows())[2].player)
        v.update_identities(frame(5,name="South",face=OTHER,ocr=True))
        self.assertEqual(panel.engine_identities(v.identities.rows())[2].player,2)
        self.assertNotIn(3,v.vision.nickname_seats)
        self.assertEqual(v.observed_route.hand,"same")
        v.tracker.invalidate.assert_not_called()

    def test_unknown_number_only_multiple_clear_glyph_changes_isolate(self):
        import numpy as np
        from poker_ai_pro import replay_cues as cues
        detect=cues.RoomBoundary()
        pixels=np.zeros((984,556,3),dtype=np.uint8)
        digits=np.zeros((6,24,16),dtype=np.uint8)
        with (patch.object(cues,"room_glyphs",return_value=digits),
              patch.object(cues,"score_template",return_value=.81)):
            self.assertFalse(detect.changed(pixels,"compact"))
            digits[0]=255
            self.assertFalse(detect.changed(pixels,"compact"))
            digits[2]=255
            self.assertTrue(detect.changed(pixels,"compact"))
            self.assertFalse(detect.changed(pixels,"compact"))
        v=self.v
        v.update_identities(frame(1,room=None,name="North"))
        moved=frame(2,room=None)
        moved.fields["identity.room_change"]=Field(True,.78)
        clean=v.update_identities(moved)
        self.assertNotIn("table_id",clean.fields)
        self.assertNotIn("identity.room_change",clean.fields)
        self.assertIsNone(v.identities.room[1])
        self.assertIsNone(v.identities.rows()[2].player)
        v.tracker.invalidate.assert_called_once()

    def test_lobby_requires_fresh_names_and_discards_corrections(self):
        v=self.v
        v.update_identities(frame(1,name="North"))
        v.identities.change(3,2)
        self.assertEqual(v.identities.rows()[2].player,2)
        v.update_identities(Observation("2","desktop",900_000_000,"h5",
                                        {"surface":Field("lobby",.99)},"lobby"))
        self.assertEqual(v.vision.nickname_seats,set(range(1,10)))
        self.assertFalse(v.identities.corrections)
        self.assertIsNone(v.identities.rows()[2].player)

    def test_only_confirmed_profiles_pass_and_conflicting_names_are_withheld(self):
        rows = (SeatIdentity("a","pending",1,"a",77),SeatIdentity("b","conflict",2,"b",2,manual=True),
                SeatIdentity("South","known",2,"South",8),SeatIdentity("New","new_read",name="New"))
        self.assertEqual([row.player for row in panel.engine_identities(rows)],[None,None,2,None])
        self.assertEqual([row.name for row in panel.recording_identities(rows)],[None,None,"South","New"])
        self.assertFalse(any(x.raw for x in panel.recording_identities(rows)[:2]))

    def test_expired_amounts_removed_from_live_readout_but_preserved_in_evidence(self):
        v=self.v
        v.active=4
        v.footer=Mock()
        v.training_advice=None
        v.expiry_timer=None
        v.confirmed_readings=()
        v.tabs={}
        v.readouts.update=Mock()
        v.latest=dict(status=dict(pot=120,call_cost=38),evidence={"pot.total":120},
                      table_readings=dict(seats=[dict(reference="old",bet=38)]))
        with patch.object(panel,"perf_counter_ns",return_value=panel.FRESH_NS+1):
            v.expire(4,0)
        self.assertEqual(v.readouts.update.call_args.args[0],{})
        self.assertEqual(v.latest["table_readings"]["seats"][0]["bet"],38)
        self.assertEqual(v.latest["evidence"]["pot.total"],120)
        self.assertIsNone(v.latest["status"]["pot"])
        self.assertIsNone(v.latest["status"]["call_cost"])
        self.assertIsNone(v.latest["table_readings"]["seats"][0]["reference"])
        v.clear_training.assert_called_once()
