from unittest import TestCase
from unittest.mock import patch
from poker_ai_pro.observation import Field
from poker_ai_pro.offline_review.dynamic164 import Dynamic164
from tests import test_dynamic164 as fixtures


class Opening225(TestCase):
    def setUp(self):
        self.f = fixtures.DynamicEvidence()
        self.f.setUp()
        self.f.d = Dynamic164(6,panel_names=True)

    def start(self, held):
        f = self.f
        self.assertEqual(f.pair(1,9,held),"verified")
        with patch.object(f.d,"observe"):
            f.frame(2,9,held)
        f.o.fields["seat.4.occupied"] = Field()
        self.assertEqual(f.d.observe(f.st,f.o,f.ids)["status"],"blocked")

    def test_first_direct_then_controls_and_complete_roster(self):
        for held in ((2,4,5,6,7,8,9),(1,2,4,5,6,7,8)):
            self.setUp()
            self.start(held)
            f = self.f
            second = f.frame(2,9,held,cover=True)
            self.assertEqual(second["status"],"verified",second)
            self.assertTrue(second["hero_recovered"])
            self.assertIsNone(f.o.fields["squid.seat.1"].value)
            self.assertEqual(f.d.ledger.seats[1] in f.d.ledger.current.holders,1 in held)
            self.assertEqual(f.frame(2,9,held,unknown=range(1,10))["status"],"verified")

    def test_conflicts_and_identity_changes_veto(self):
        held = (2,4,5,6,7,8,9)
        self.start(held)
        self.assertEqual(self.f.frame(2,9,(2,3,5,6,7,8,9),cover=True)["status"],"blocked")
        self.setUp()
        self.start(held)
        self.f.ids.occupant_generation[2]+=1
        self.assertEqual(self.f.frame(2,9,held,cover=True)["status"],"blocked")

    def test_new_player_does_not_inherit(self):
        f = self.f
        self.assertEqual(f.pair(1,9,(2,9)),"verified")
        owner = f.d.ledger.seats[9]
        f.names[8]=78
        f.ids.occupant_generation[9]+=1
        self.assertEqual(f.pair(2,9,(2,),7),"verified")
        current=f.d.ledger.current
        self.assertIn(owner,current.away & current.holders)
        self.assertNotIn(f.d.ledger.seats[9],current.holders)
