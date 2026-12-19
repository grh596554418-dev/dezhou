"""Bound pending blind evidence at the first independently confirmed opening."""
from unittest import TestCase
from unittest.mock import patch
from poker_ai_pro.observation import Field
from tests import test_dynamic164 as fixtures


class Badge204(TestCase):
    def setUp(self):
        self.f = fixtures.DynamicEvidence()
        self.f.setUp()
        self.f.pair(9,9,(1,2,3,4,5,6,8),1)
        self.active = (1,2,3,4,5,6,7,9)

    def feed(self, *, stage="ok", covered=True, gap=False, change=None):
        f = self.f
        with patch.object(f.d,"observe"):
            f.frame(10,self.active,(1,2,3,4,5,6),1,cover=covered)
        f.o.fields["seat.1.stack"] = Field(826,.89)
        if stage != "ok":
            f.st.status = stage
            f.st.hand_id = None
        if change:
            change(f)
        return f.d.observe(f.st, f.o, f.ids, gap=gap)

    def anchor(self):
        self.assertEqual(self.feed(stage="opening_evidence_unconfirmed",covered=False)["status"],"blocked")

    def test_first_confirmed_hand_honours_departed_holder(self):
        self.anchor()
        event = self.feed()
        self.assertEqual(event["status"],"verified")
        self.assertTrue(event["hero_recovered"])
        self.assertEqual(len(event["round"]["away"]),1)
        self.assertEqual(self.f.d.ledger.current.total,8)
        self.assertIsNone(self.f.o.fields["squid.seat.1"].value)
        self.assertIsNone(self.f.st.squid_owners[0])

    def test_transition_cannot_extend_anchor(self):
        self.anchor()
        for _ in range(9):
            self.feed(stage="awaiting_confirmation")
        self.assertEqual(self.feed()["status"],"blocked")

    def test_reject_contradictions(self):
        for key, value in (("seat.1.stack",701), ("pot.collected",27), ("pot.total",42),
                           ("seat.5.occupied",False), ("seat.8.occupied",True), ("dealer",2),
                           ("hand.settlement_banner",True), ("squid.remaining",2),
                           ("seat.1.not_dealt",True), ("squid.seat.7","present")):
            with self.subTest(key=key):
                self.setUp()
                self.anchor()
                def change(f):
                    f.o.fields[key] = Field(value,.9,reason="badge_match")
                self.assertEqual(self.feed(change=change)["status"],"blocked")
                self.assertEqual(self.f.d.ledger.hand_id,"desktop:9")

    def test_gap_identity_and_observation_boundaries(self):
        for mode in ("gap","different_epoch","different_table","different_name","conflict","takeover"):
            with self.subTest(mode=mode):
                self.setUp()
                self.anchor()
                def change(f):
                    if mode == "different_epoch":
                        f.ids.occupant_generation[1] += 1
                    elif mode == "different_name":
                        f.names[0] = 88
                    elif mode == "different_table":
                        f.ids.room = ("desktop","888","H5")
                    elif mode == "conflict":
                        f.ids.transitions[1] = ("replaced",)
                    elif mode == "takeover":
                        f.st.hand_start_kind = "takeover"
                self.assertEqual(self.feed(gap=mode=="gap",change=change)["status"],"blocked")

    def test_no_direct_no_recovery(self):
        self.feed(stage="opening_evidence_unconfirmed")
        self.assertEqual(self.feed()["status"],"blocked")
        self.assertEqual(self.feed()["status"],"blocked")

    def test_unknown_gap_cannot_authorize_from_direct_only(self):
        self.feed(gap=True)
        self.anchor()
        self.assertEqual(self.feed()["status"],"blocked")
        self.assertEqual(self.feed()["status"],"blocked")
