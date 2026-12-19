"""Desktop captions are sticky, the decision and recording rows fail closed."""
from unittest import TestCase

from poker_ai_pro.observation import Observation, Field
from poker_ai_pro.offline_review.identities import HistoryDirectory, SeatIdentities


A = bytes(range(120)).hex()
B = bytes(reversed(range(120))).hex()
C = bytes((i % 2)*120 for i in range(120)).hex()


class TestIdentityLock161(TestCase):
    def setUp(self):
        self.directory = HistoryDirectory(None)
        self.directory.labels = {"甲": 1, "乙": 2, "丙": 3}
        self.directory.players = {1: ("甲", 9), 2: ("乙", 3), 3: ("丙", 4)}
        self.seats = SeatIdentities(self.directory, lock_until_restart=True)
        self.assertEqual(self.seats.display_labels(), ())
        self.seats.start_playback()
        self.assertEqual(self.seats.display_labels(), ())

    def show(self, index, name=None, face=A, *, action=None, occupied=True, ink=None,
             auto=False, room="A", status="ok", surface="table", stack=28, ocr=False):
        fields = {"surface": Field(surface, .9), "table_id": Field(room, .91),
                  "seat.2.occupied": Field(occupied, .9),
                  "seat.2.stack": Field(stack, .9),
                  "seat.2.avatar_signature": Field(face, .87, reason="avatar_side_texture"),
                  "seat.2.nickname_signature": Field(ink, .9),
                  "seat.2.name": Field(name, .78 if ocr else .9,
                                       reason="nickname_ocr" if ocr else "centered_nickname_template"),
                  "seat.4.occupied": Field(True, .9),
                  "seat.4.name": Field("丙", .9),
                  "seat.4.avatar_signature": Field(C, .9),
                  "hand.action_labels": Field((None, action) + (None,)*7, .86),
                  "hand.auto_play": Field((False, auto) + (False,)*7, .9)}
        self.seats.update(Observation(str(index), "desktop", index*500_000_000, "H5", fields, status))
        return self.seats.rows()[1]

    def test_caption_does_not_requery_history_or_override_correction(self):
        self.show(1, "甲")
        before = self.seats.display_labels()
        self.assertEqual((len(before), before[1], before[3]), (9, "甲（9手）", "丙（4手）"))
        self.directory.players[1] = ("甲", 12)
        self.directory.players[3] = ("丙", 14)
        self.assertEqual(self.show(2).hands, 9)
        self.assertEqual(self.seats.display_labels(), before)
        self.seats.change(2, 2)
        manual = self.seats.display_labels()
        self.assertEqual((manual[1], manual[3]), ("乙（3手）", "丙（4手）"))
        for index in range(3, 22):
            row = self.show(index, "陌生读数", ocr=True)
            self.assertIsNone(row.player)
            self.assertEqual(self.seats.display_labels(), manual)
            self.assertFalse(self.seats.rescan_seats)
        self.assertTrue(self.show(22).manual)
        self.seats.undo(2)
        self.assertEqual(self.seats.display_labels()[1], "甲（12手）")

    def test_overlay_capture_loss_and_matching_text_are_not_replacements(self):
        self.show(1, "甲", ink=A)
        self.seats.change(2, 2)
        before = self.seats.display_labels()
        i = 1
        for evidence in (dict(action="fold"), dict(auto=True), dict(stack=0),
                         dict(occupied=None), dict(ink=A), dict(status="capture_failed")):
            for _ in range(19):
                i += 1
                self.assertIsNone(self.show(i, face=B, **evidence).name)
                self.assertFalse(self.seats.rescan_seats)
                self.assertEqual(self.seats.display_labels(), before)
        self.assertTrue(self.show(i+1).manual)
        self.assertEqual(self.seats.display_labels(), before)

    def test_residual_face_cannot_refill_a_vacancy_without_occupancy(self):
        self.show(1, occupied=False)
        self.show(2, occupied=False)
        for index in range(3, 10):
            row = self.show(index, "乙", face=B, occupied=None)
            self.assertEqual(row.status, "empty")
            self.assertEqual(self.seats.display_labels()[1], "空座")
            self.assertFalse(self.seats.rescan_seats)
        self.show(10, face=B)
        self.assertEqual(self.seats.display_labels()[1], "空座")
        self.show(11, face=B)
        self.assertEqual(self.seats.rescan_seats, {2})

    def test_local_departure_newcomer_and_lobby(self):
        self.show(1, "甲")
        self.seats.change(2, 2)
        self.assertIsNone(self.show(2, occupied=False).name)
        self.assertEqual(self.seats.display_labels()[1], "乙（3手）")
        self.assertEqual(self.show(3, occupied=False).status, "empty")
        self.assertEqual(self.seats.display_labels()[1], "空座")
        self.show(4, face=B)
        self.assertEqual(self.seats.display_labels()[1], "空座")
        self.show(5, face=B)
        self.assertEqual(self.seats.rescan_seats, {2})
        self.assertFalse(self.show(6, "甲", face=B).manual)
        self.assertEqual(self.seats.display_labels()[1:4], ("甲（9手）", "待确认", "丙（4手）"))
        self.show(7, room="B")
        self.assertEqual(self.seats.display_labels()[1], "待确认")
        self.show(8, surface="lobby")
        self.assertEqual(self.seats.display_labels(), ())

    def test_real_portrait_requires_sustained_evidence_without_sparse_gaps(self):
        self.show(1, "甲", ink=A)
        self.seats.change(2, 2)
        for i in (2, 20, 40, *range(41, 52)):
            self.assertIsNone(self.show(i, face=B, ink=B).name)
            self.assertEqual(self.seats.display_labels()[1], "乙（3手）")
            self.assertFalse(self.seats.rescan_seats)
        self.show(52, face=B, ink=B)
        self.assertEqual(self.seats.rescan_seats, {2})
        self.assertEqual(self.seats.display_labels()[1], "待确认")
        self.assertEqual(self.show(53, "甲", face=B).player, 1)

    def test_no_name_or_avatar_is_learned_from_action_ribbons(self):
        for i, text in enumerate(("加注", "加 注", "计牌", "计牌", "ALL-IN", "弃牌", "跟注"), 1):
            self.assertIsNone(self.show(i, text, face=B, ocr=True).name)
            self.assertNotIn(2, self.seats.anchors)
        self.show(8, "丙", face=B, action="fold")
        self.assertNotIn(2, self.seats.anchors)
        self.show(9)
        self.assertEqual(self.seats.rescan_seats, {2})
        self.assertEqual(self.show(10, "甲").name, "甲")

    def test_one_flank_dimming_vetoes_replacement(self):
        initial = bytes(80+(i*17)%150 for i in range(120))
        dimmed = bytes(int(v*.6) if i%10<5 else 255-v for i,v in enumerate(initial))
        self.show(1, "甲", initial.hex())
        for i in range(2, 20):
            self.assertIsNone(self.show(i, face=dimmed.hex()).name)
            self.assertEqual(self.seats.display_labels()[1], "甲（9手）")
            self.assertFalse(self.seats.rescan_seats)
