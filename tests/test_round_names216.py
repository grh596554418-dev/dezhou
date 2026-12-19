from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from tests import test_dynamic164 as fixtures, test_participation86 as eight
from poker_ai_pro.offline_review.dynamic164 import Dynamic164
from poker_ai_pro.offline_review.identities import SeatIdentity
from poker_ai_pro.participation86 import capture
from poker_ai_pro.verify95 import binding


class RoundNames216(TestCase):
    def setUp(self):
        self.f = fixtures.DynamicEvidence()
        self.f.setUp()
        self.f.d = Dynamic164(6, panel_names=True)

    def test_manual_edit_then_save_corrected_not_old_identity(self):
        f=self.f
        self.assertEqual(f.pair(1,8),"verified")
        self.assertEqual(f.pair(2,8,(3,)),"verified")
        before=f.d.ledger.current
        f.names[2]=48
        self.assertEqual(f.frame(2,8,(3,))["status"],"verified")
        self.assertEqual(f.d.ledger.current,before)
        with TemporaryDirectory() as folder:
            p=Path(folder)/"round.json"
            f.d.save(p)
            f.d.reset()
            f.names[2]=3
            f.frame(2,8,(3,))
            with self.assertRaises(ValueError):
                f.d.restore(p)
            f.d.reset()
            f.names[2]=48
            f.frame(2,8,(3,))
            f.d.restore(p)
            self.assertIn(f.d.ledger.seats[3],f.d.ledger.current.holders)

    def test_duplicate_then_hidden_and_named_preserve_seats(self):
        f=self.f
        f.names[2]=f.names[3]
        self.assertEqual(f.pair(1,8),"verified")
        old=f.d.ledger.seats
        self.assertNotEqual(old[3],old[4])
        f.ids.transitions[3]=("named",)
        f.ids.panel_rows216=lambda: (SeatIdentity(status="conflict"),)*9
        self.assertEqual(f.frame(1,8)["status"],"verified")
        self.assertEqual(f.d.ledger.seats,old)
        f.ids.transitions[3]=("replaced",)
        self.assertEqual(f.frame(1,8)["status"],"blocked")
        f.ids.transitions.clear()
        self.assertEqual(f.frame(1,8,(4,))["status"],"blocked")

    def test_edit_then_return(self):
        f=self.f
        f.pair(1,8)
        f.pair(2,8,(8,))
        f.names[7]=42
        self.assertEqual(f.frame(2,8,(8,))["status"],"verified")
        self.assertEqual(f.pair(3,7,left=6),"verified")
        f.ids.occupant_generation[8]+=1
        self.assertEqual(f.pair(4,8,(8,),left=6),"verified")
        self.assertEqual(f.d.ledger.current.total,7)

    def test_eight_dealt_requires_seat_and_badges_not_name_ocr(self):
        r=eight.sample()
        d=self.f.d
        def direct(n,prev=None):
            def adapter(previous,state,replay,obs,lineup,dealt):
                obs.fields.pop("seat.9.name")
                d._ids=self.f.ids
                d._frame=(state,obs)
                d._eligible=True
                d.hand_id=state.hand_id
                return capture(previous,state,replay,obs,{},dealt,panel_tracker=d)
            with patch.object(eight,"capture",adapter):
                return eight.frame(r,n,prev)
        first=direct(1)
        second=direct(2,first)
        self.assertEqual(eight.resolve_record(r)[1]["status"],"verified")
        self.assertTrue(binding(r["input_snapshot"])["round86"]["panel216"])
        self.f.ids.occupant_generation[9]+=1
        third=direct(3,second)
        self.assertIsNone(eight.resolve_record(r)[0])
        self.f.ids.transitions[9]=("empty",)
        self.assertIsNone(direct(4,third))
