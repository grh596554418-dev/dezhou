from unittest import TestCase
from unittest.mock import patch

from poker_ai_pro.offline_review.identities import SeatIdentity
from poker_ai_pro.offline_review.seat179 import Seats,without_ribbons


class Lineup179(TestCase):
    def setUp(self):
        self.detector=Seats()

    def frame(self,*names,known=(),manual=False,field=None,ink=None):
        rows=tuple(SeatIdentity(name=n,manual=manual) for n in names)
        with patch("poker_ai_pro.offline_review.seat179.nickname_signature", return_value=ink):
            return self.detector.observe(rows,dict(zip(known,known)),(field or {}).get,
                                         object() if ink else None,"compact")

    def test_same_ink_does_not_assign_a_name(self):
        sig=bytes(range(120)).hex()
        self.frame("a","b",ink=sig)
        self.assertIsNone(self.frame("x","y",ink=sig))
        self.assertEqual(self.detector.names,{1:"x",2:"y"})
        self.assertEqual(self.frame("q","z",manual=True,ink=sig),"lineup_changed")

    def test_known_or_unreadable_switch_keeps_boundary(self):
        sig=bytes(range(120)).hex()
        self.frame("a","b",known=("a","b"),ink=sig)
        self.assertEqual(self.frame("c","d",ink=sig),"lineup_changed")
        self.assertEqual(self.frame("e","f"),"lineup_changed")

    def test_vacancy_requires_two_independent_reads_each_way(self):
        present={"seat.1.occupied":True}
        empty={"seat.1.occupied":False}
        self.frame("a",field=present)
        self.frame(None,field=empty)
        self.frame(None,field=dict(empty,**{"hand.action_labels":["fold"]}))
        self.frame(None,field=empty)
        self.assertIsNone(self.frame("a",field=present))
        self.assertIsNone(self.frame("a",field=present))
        for _ in range(2):self.assertIsNone(self.frame(None,field=empty))
        self.assertIsNone(self.frame("a",field=present))
        self.detector.cover()
        self.assertIsNone(self.frame("a",field=present))
        self.assertEqual(self.frame("a",field=present),"reoccupied_seat")

    def test_ribbon_does_not_enter_recorded_names_or_raw(self):
        rows=(SeatIdentity(name="加注",raw="加注"),SeatIdentity(raw="Fold"),
              SeatIdentity(name="Fold",manual=True),SeatIdentity(name="player"))
        self.assertEqual(without_ribbons(rows),(SeatIdentity(),SeatIdentity(),*rows[2:]))
