from unittest import TestCase
from unittest.mock import patch

from poker_ai_pro.observation import Field
from poker_ai_pro.offline_review.dynamic164 import Dynamic164
from tests import test_dynamic164 as fixtures


class Hero245(TestCase):
    held = (2,4,5,6,7,8)

    def setUp(self):
        self.f = f = fixtures.DynamicEvidence()
        f.setUp()
        f.d = Dynamic164(6,panel_names=True)
        self.assertEqual(f.pair(1,9,self.held),"verified")

    def raw(self, hand, cover):
        f = self.f
        with patch.object(f.d,"observe"):
            f.frame(hand,9,self.held,cover=cover)
        f.st.hero_cards = ("9d","5h")
        f.o.fields.update({"hero.1":Field("9d",1),"hero.2":Field("5h",1),
                           "hero.to_act":Field(cover,1),"hand.action_labels":Field((None,)*9,1)})

    def pending(self):
        f = self.f
        self.raw(2,False)
        f.st.status = "awaiting_confirmation"
        f.st.hand_id = f.st.dealer = f.st.street = f.st.squid_remaining = f.st.squid_owners = None
        f.o.fields["seat.6.occupied"] = Field()
        self.assertEqual(f.d.observe(f.st,f.o,f.ids)["status"],"blocked")
        self.raw(2,True)

    def test_pair_of_identical_forced_posts(self):
        self.pending()
        f = self.f
        packet = f.d.observe(f.st,f.o,f.ids)
        self.assertEqual(packet["status"],"verified",packet)
        self.assertTrue(packet["hero_recovered"])
        self.assertNotIn(packet["seats"]["1"],packet["round"]["holders"])

    def test_pending_must_match(self):
        for key,value in (("hero.2","5d"),("pot.total",40),("squid.seat.4","absent")):
            self.setUp()
            self.pending()
            f = self.f
            f.o.fields[key] = Field(value,1,reason="clear_badge_area")
            self.assertEqual(f.d.observe(f.st,f.o,f.ids)["status"],"blocked")
        self.setUp()
        self.pending()
        f = self.f
        f.ids.occupant_generation[1] += 1
        self.assertEqual(f.d.observe(f.st,f.o,f.ids)["status"],"blocked")

    def test_missing_occupancy_needs_same_hand_and_epoch(self):
        for hand,changed in ((1,False),(1,True),(2,False)):
            self.setUp()
            f = self.f
            self.raw(hand,True)
            f.o.fields["seat.1.occupied"] = Field(reason="seat_unconfirmed")
            f.st.seats = (True,)*9
            f.st.sources219 = (("seat.1.stack","desktop:2"),)
            f.ids.occupant_generation[1] += int(changed)
            packet = f.d.observe(f.st,f.o,f.ids)
            if changed or hand!=1:
                self.assertEqual(packet["status"],"blocked")
            else:
                self.assertEqual(packet["status"],"verified",packet)
                self.assertEqual(packet["locks218"]["owners"],{"1":"absent"})
