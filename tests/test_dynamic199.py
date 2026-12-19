"""Regression coverage for opening occlusion and participant continuity."""
from unittest import TestCase
from unittest.mock import patch

from poker_ai_pro.observation import Field
from tests import test_dynamic164 as fixtures


class DynamicRecovery(TestCase):
    def setUp(self):
        self.x = fixtures.DynamicEvidence()
        self.x.setUp()

    def opening(self, **kwargs):
        x = self.x
        with patch.object(x.d, "observe"):
            x.frame(1, 6)
        x.o.fields["seat.5.occupied"] = Field()
        x.d.observe(x.st, x.o, x.ids)
        self.assertIsNone(x.d.ledger.current)
        return x.frame(1, 6, cover=True, **kwargs)

    def test_opening_direct_then_covered(self):
        result = self.opening()
        self.assertEqual(result["status"], "verified")
        self.assertTrue(result["hero_recovered"])
        self.assertEqual(self.x.d.ledger.current.total, 5)
        self.assertIsNone(self.x.o.fields["squid.seat.1"].value)

    def test_gap_cannot_bridge_opening(self):
        self.assertEqual(self.opening(gap=True)["status"], "blocked")
        self.assertEqual(self.x.pair(1, 6, cover=True), "blocked")
        self.assertIsNone(self.x.d.ledger.current)

    def test_opening_incomplete_other_badge(self):
        self.assertEqual(self.opening(unknown=(4,))["status"], "blocked")
        self.assertIsNone(self.x.d.ledger.current)

    def test_away_holder_new_arrival_then_gap(self):
        x = self.x
        x.names = [None]*9
        held = (1,2,5,6,7,8,9)
        seated = (1,2,3,4,5,6,7,9)
        left = (1,2,5,6,7,9)
        self.assertEqual(x.pair(9,9,held,1), "verified")
        departed = x.d.ledger.seats[8]
        x.ids.occupant_generation[8] += 1
        for hand in (10,11):
            self.assertEqual(x.pair(hand,seated,left,1), "verified")
            self.assertEqual(x.d.ledger.current.total, 8)
            self.assertEqual(x.d.ledger.current.away, {departed})
        x.ids.occupant_generation[8] += 1
        self.assertEqual(x.pair(12,9,left,2,cover=True), "blocked")
        self.assertEqual(x.frame(12,9,left,2,gap=True)["status"], "blocked")
        self.assertEqual(x.pair(12,9,left,2,cover=True), "blocked")
        self.assertEqual(x.pair(12,9,left,2), "verified")
        self.assertEqual(x.d.ledger.current.total, 9)
        self.assertEqual(x.d.ledger.current.liability_bb, 54)
        self.assertIn(departed, x.d.ledger.current.holders)
        self.assertIn(departed, x.d.ledger.current.away)
        self.assertNotEqual(x.d.ledger.seats[8], departed)

    def test_unrecognised_holder_cannot_be_counted_as_new(self):
        x = self.x
        x.names = [None]*9
        x.pair(9,9,(8,),7)
        x.ids.occupant_generation[8] += 1
        x.pair(10,(1,2,3,4,5,6,7,9),(),7)
        x.ids.occupant_generation[8] += 1
        self.assertEqual(x.pair(11,9,(8,),7), "blocked")
        self.assertEqual(x.d.ledger.current.total, 8)
        self.assertEqual(len(x.d.ledger.current.away), 1)

    def test_new_occupant_with_matching_stack_but_different_portrait(self):
        x = self.x
        x.names = [None]*9
        x.pair(2,9,(7,),7)

        def frame(face, gap=False):
            with patch.object(x.d, "observe"):
                x.frame(2,9,(7,),7)
            x.o.fields["seat.8.avatar_signature"] = Field(face,.9)
            x.o.fields["seat.8.stack"] = Field(850,.9)
            return x.d.observe(x.st, x.o, x.ids, gap=gap)["status"]

        face = "ffff00110077"
        frame(face)
        frame(face)
        x.ids.transitions[8] = ("replaced",)
        other = "0000ffeeffaa"
        frame(other)
        frame(other)
        x.ids.transitions.clear()
        x.ids.occupant_generation[8] += 1
        self.assertEqual(frame(other), "blocked")
        self.assertEqual(frame(other), "blocked")

    def _sequence(self, incorrect=False, gap=False, conflict=False):
        x = self.x
        x.pair(1,9,(1,))
        x.frame(2,9,gap=True)
        original = [500 + s for s in range(9)]
        paid = [v+36 if i<7 else v for i,v in enumerate(original)]
        if incorrect:
            paid[0] += 1

        def sample(hand, held, stacks, *, settled=False, gap=False):
            with patch.object(x.d, "observe"):
                x.frame(hand,9,held)
            if hand == 3:
                x.st.dealer = 2
                x.o.fields["dealer"] = Field(2,.9)
            if settled:
                x.st.status = "hand_settled"
                x.o.fields["hand.settlement_banner"] = Field(True,.9)
                x.o.fields["squid.remaining"] = Field()
            for s,n in enumerate(stacks,1):
                bet = x.o.fields[f"seat.{s}.bet"].value
                x.o.fields[f"seat.{s}.stack"] = Field(n if hand == 3 else n-3-bet,.9)
            if conflict and hand == 4:
                x.o.fields["squid.seat.1"] = Field("absent",.9,reason="badge_conflict")
            return x.d.observe(x.st,x.o,x.ids,gap=gap)

        for _ in range(2):
            sample(3,tuple(range(1,8)),original)
        sample(3,(),paid,settled=True,gap=gap)
        sample(4,(),paid)
        self.assertEqual(len(x.d.ledger.events),1)
        sample(4,(),paid)
        return x.d.ledger

    def test_restart_preserves_old_segment_and_history(self):
        from types import SimpleNamespace
        from poker_ai_pro.ledger163 import Ledger
        from poker_ai_pro.offline_review.squid_ui166 import history

        ledger = self._sequence()
        self.assertEqual([e["kind"] for e in ledger.events], ["start", "restart"])
        self.assertEqual(len(ledger.events[0]["state"]["holders"]),1)
        self.assertEqual(ledger.current.remaining,8)
        self.assertEqual(ledger.serial,2)
        self.assertFalse(self.x.d._gap)
        restored = Ledger.from_dict(ledger.as_dict())
        self.assertEqual(restored.as_dict(),ledger.as_dict())
        listing = history(self.x.d,SimpleNamespace(players={}))
        self.assertIn("自动分段",listing)
        self.assertNotIn("人工核对",listing)
        broken = ledger.as_dict()
        broken["events"][-1]["proof"]["paid"][0] += 1
        with self.assertRaises(ValueError):
            Ledger.from_dict(broken)

    def test_bad_payout_gap_and_conflict_fail_closed(self):
        for reason in ("incorrect","gap","conflict"):
            self.setUp()
            with self.subTest(reason=reason):
                ledger = self._sequence(**{reason:True})
                self.assertEqual([e["kind"] for e in ledger.events],["start"])

    def test_restart_rejects_two_missing_nonholders(self):
        from poker_ai_pro.ledger163 import Ledger
        from poker_ai_pro.round162 import Round
        event = self._sequence().events[-1]
        ledger = Ledger(6)
        seats = {i:str(i) for i in range(1,8)}
        ledger.correct(event["proof"]["prior_hand"], seats, Round(
            list(seats.values())+["left1","left2"], away={"left1","left2"}), "手动核验")
        self.assertTrue(ledger.current.blocked)
        with self.assertRaises(ValueError):
            ledger.restart(event["hand_id"],event["seats"],event["proof"])
