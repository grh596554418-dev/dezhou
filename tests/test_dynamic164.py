from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

from poker_ai_pro.observation import Field, Observation
from poker_ai_pro.offline_review.dynamic164 import Dynamic164
from poker_ai_pro.offline_review.identities import SeatIdentity
from poker_ai_pro.seat_rules import blind_seats


class DynamicEvidence(TestCase):
    def setUp(self):
        self.d = Dynamic164(6)
        self.index = 0
        self.names = list(range(1, 10))
        self.ids = SimpleNamespace(room_changed=False, room=("desktop", "512345", "H5"),
                                   occupant_generation=[0]*10, transitions={}, rows=self.rows)

    def rows(self):
        return tuple(SeatIdentity(name=str(p), status="known", player=p) if p else SeatIdentity()
                     for p in self.names)

    def frame(self, hand, n, held=(), left=None, *, cover=False, opening=True, gap=False, ante=None,
              unknown=(), extra=()):
        self.index += 1
        self.seats = tuple(range(1, n+1)) if type(n) is int else tuple(n)
        if left is None:
            left = len(self.seats)-1-len(held)
        sb, bb = blind_seats(1, self.seats)
        pot = len(self.seats)*3 if ante is None else ante
        fields = {"surface": Field("table", 1), "hand.settlement_banner": Field(False, 1),
                  "squid.remaining": Field(left, .9, reason="pink_counter_digit"),
                  "dealer": Field(1, 1), "pot.total": Field(pot+9, .9), "pot.collected": Field(pot, .9)}
        for s in range(1, 10):
            fields[f"seat.{s}.occupied"] = Field(s in self.seats or s in extra, 1)
            fields[f"seat.{s}.bet"] = Field(3 if s == sb else 6 if s == bb else 0, 1)
            value = "present" if s in held else "absent"
            fields[f"squid.seat.{s}"] = Field(value, .9, reason="badge_match" if s in held else "clear_badge_area")
            if s in unknown or s not in self.seats:
                fields[f"squid.seat.{s}"] = Field()
        if cover:
            fields["squid.seat.1"] = Field(reason="bottom_badge_covered_by_controls")
        o = self.o = Observation(f"desktop:{self.index}", "desktop", self.index*200_000_000, "H5", fields)
        st = self.st = SimpleNamespace(hand_id=f"desktop:{hand}", status="ok", revision=self.index,
                                       evidence=o.frame_id, dealer=1, street="preflop", hero_to_act=cover,
                                       hand_start_kind="opening" if opening else "takeover", squid_remaining=left,
                                       squid_owners=tuple(fields[f"squid.seat.{s}"].value for s in range(1, 10)))
        return self.d.observe(st, o, self.ids, gap=gap)

    def pair(self, *args, **kwargs):
        self.frame(*args, **kwargs)
        return self.frame(*args, **kwargs)["status"]

    def test_six_to_nine_and_bound_evidence(self):
        for number in range(6, 10):
            self.setUp()
            self.assertEqual(self.pair(1, number), "verified")
            self.assertEqual(self.d.ledger.current.total, number-1)
            result = self.d(self.st, self.seats, self.o)
            self.assertEqual(result["status"], "legacy" if number == 9 else "verified")
            self.assertEqual(self.d(self.st, self.seats[:-2], self.o)["status"], "blocked")
            before, old = self.o, self.st
            self.frame(1, number)
            self.assertEqual(self.d(old, self.seats, before)["status"], "blocked")

    def test_departure_does_not_reduce_total(self):
        full = (4,5,6,8,9)
        left = (5,6,8,9)
        eight = (1,2,3,5,6,7,8,9)
        self.assertEqual(self.pair(1,9,full,3), "verified")
        self.assertEqual(self.pair(2,eight,left,3,cover=True), "verified")
        result = self.d(self.st,self.seats,self.o)
        self.assertTrue(result["hero_recovered"])
        self.assertEqual(self.d.ledger.current.total, 8)
        self.assertEqual(len(self.d.ledger.current.away), 1)
        self.assertEqual(self.frame(2,eight,left,3,extra=(4,))["status"],"verified")
        self.assertEqual(self.d.ledger.current.total,8)
        self.ids.occupant_generation[4] += 1
        self.names[3] = 21
        self.assertEqual(self.pair(3,9,left,4), "verified")
        self.assertEqual(self.d.ledger.current.total, 9)
        self.assertEqual(self.d.ledger.current.liability_bb, 54)
        self.assertEqual(self.d(self.st,self.seats,self.o)["status"],"verified")

    def test_cold_midround_block_and_explicit_restore(self):
        self.assertEqual(self.pair(2,8,(5,6,7,8),3,opening=False), "blocked")
        self.assertIsNone(self.d.ledger.current)
        self.d.correct({5,6,7,8}, 1, 0, reason="录像已确认")
        self.assertEqual(self.pair(2,8,(5,6,7,8),3), "verified")
        self.assertEqual(self.d.ledger.current.total, 8)
        self.assertEqual(self.frame(2,8,(5,6,7,8),3,unknown=(4,))["status"], "blocked")
        self.assertEqual(self.frame(2,8,(5,6,7,8),3,gap=True)["status"], "blocked")
        self.assertEqual(self.pair(2,8,(5,6,7,8),3), "verified")

    def test_multiple_departures_and_return(self):
        self.pair(1,8)
        self.assertEqual(self.pair(2,6,left=7),"blocked")
        self.assertTrue(self.d.ledger.current.blocked)
        self.assertEqual(self.pair(3,8,left=7),"verified")
        self.assertEqual(self.d.ledger.current.total,7)

    def test_cover_needs_direct_and_clean_frames(self):
        self.assertEqual(self.pair(1,7,cover=True),"blocked")
        self.assertEqual(self.frame(1,7)["status"],"verified")
        self.assertEqual(self.frame(1,7,cover=True)["status"],"verified")
        self.assertEqual(self.frame(1,7,(4,),left=6)["status"],"blocked")
        self.assertEqual(self.frame(1,7,unknown=(2,))["status"],"blocked")
        self.ids.room_changed = True
        self.frame(2,7,(4,),opening=False)
        self.assertIsNone(self.d.ledger.current)

    def test_named_return_and_correction(self):
        self.pair(1,9,(2,9))
        self.pair(2,8,(2,),6)
        self.assertEqual(self.pair(3,9,(2,9),6),"verified")
        self.assertEqual(self.d.ledger.current.total,8)
        self.names[2] = 44
        self.assertEqual(self.frame(3,9,(2,9),6)["status"],"blocked")
        self.d.correct({2,9},0,0,reason="纠正身份")
        self.assertEqual(self.pair(3,9,(2,9),6),"verified")
        with TemporaryDirectory() as t:
            path=Path(t)/"squid.json"
            self.d.save(path)
            self.d.reset()
            self.frame(4,9,(2,9),6)
            self.d.restore(path)
            self.assertEqual(self.pair(4,9,(2,9),6),"verified")
            self.d.room=("desktop","000111","H5")
            with self.assertRaises(ValueError):
                self.d.restore(path)

    def test_ledger_backup_dealt_and_round_reset(self):
        self.frame(1,8,ante=0)
        self.assertEqual(self.d(self.st,self.seats,self.o)["status"],"blocked")
        self.assertIsNotNone(self.d.screen())
        self.d.correct({2,3,4,5,6,7},0,6,reason="补录")
        self.assertTrue(self.d.ledger.current.blocked)
        self.assertEqual(self.pair(2,8), "blocked")
        self.setUp()
        self.pair(1,9,(2,3,4,5,6,7,8),1)
        self.assertEqual(self.pair(2,8),"verified")
        self.assertEqual(self.d.ledger.serial,2)
        self.assertEqual(self.d.ledger.current.total,7)

