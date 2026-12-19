from unittest import TestCase
from unittest.mock import patch

from poker_ai_pro.observation import Field
from poker_ai_pro.offline_review.dynamic164 import Dynamic164
from tests import test_dynamic164 as fixtures


class Away245(TestCase):
    def setUp(self):
        f=self.f=fixtures.DynamicEvidence()
        f.setUp()
        f.d=Dynamic164(6,panel_names=True)
        self.assertEqual(f.pair(1,9,(2,5,6,7),4),"verified")
        self.old=f.d.ledger.seats[7]

    def read(self, *, cover=False, waiting=True, wager=0, seat=7, left=3, gap=False):
        f=self.f
        with patch.object(f.d,"observe"):
            f.frame(2,tuple(s for s in range(1,10) if s!=seat),(2,5,6,8),left,cover=cover,extra=(seat,))
        if waiting:
            f.o.fields[f"seat.{seat}.not_dealt"]=Field(True,1)
        f.o.fields[f"seat.{seat}.bet"]=Field(wager,1)
        f.o.fields[f"squid.seat.{seat}"]=Field("present",.9,reason="badge_match")
        f.st.squid_owners=tuple(f.o.fields[f"squid.seat.{s}"].value for s in range(1,10))
        return f.d.observe(f.st,f.o,f.ids,gap=gap)

    def test_covered_hero_and_not_dealt_holder_keep_old_beneficiary(self):
        self.assertEqual(self.read()["status"],"blocked")
        result=self.read(cover=True)
        self.assertEqual(result["status"],"verified",result)
        self.assertEqual(result["away245"],{"7":self.old})
        self.assertNotIn("7",result["seats"])
        self.assertIn(self.old,result["round"]["holders"])
        self.assertIn(self.old,result["round"]["away"])
        self.assertNotIn(result["seats"]["1"],result["round"]["holders"])
        self.assertEqual(self.read(cover=True,waiting=False)["status"],"verified")

    def test_newcomer_cannot_inherit(self):
        f=self.f
        self.read()
        self.assertEqual(self.read()["status"],"verified")
        f.ids.occupant_generation[7]+=1
        f.names[6]=71
        self.assertEqual(self.read()["status"],"blocked")
        self.assertEqual(f.pair(3,9,(2,5,6,7,8),3),"blocked")
        self.assertEqual(f.pair(3,9,(2,5,6,8),4),"verified")
        self.assertNotIn(f.d.ledger.seats[7],f.d.ledger.current.holders)
        self.assertIn(self.old,f.d.ledger.current.holders & f.d.ledger.current.away)
        self.assertEqual(len(f.d.ledger.current.players),10)

    def test_counter_gap_or_unverified_owner_cannot_authorize(self):
        for edit in (dict(seat=3),dict(left=4),dict(gap=True)):
            self.setUp()
            for _ in range(2):
                self.assertEqual(self.read(**edit)["status"],"blocked")
        self.setUp()
        self.read()
        self.assertEqual(self.read()["status"],"verified")
        self.assertEqual(self.read(wager=3)["status"],"blocked")
