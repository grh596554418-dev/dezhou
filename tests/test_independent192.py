"""Unknown hand/street must not hide fresh, independent table readings."""
from copy import deepcopy
from unittest import TestCase

from tests import test_readouts186 as fixture


class Independent192(TestCase):
    def setUp(self):
        t = fixture.Readouts186()
        t.setUp()
        self.view = t.v
        self.now = 0
        self.view.enable187(clock=lambda:self.now)
        self.history = self.view.history187

    @staticmethod
    def frame(i, status="awaiting_confirmation", hand=None, street=None, pot=69):
        f=fixture.frame(i)
        f.update(boundary=("desktop",None,hand,street),status="ok",state_status=status,current=True)
        f["table"].update({"pot.total":fixture.value(pot),"pot.collected":fixture.value(69),
                          "hero.1":fixture.value(None,"unknown"),"hero.2":fixture.value(None,"unknown")})
        for k,card in enumerate(("6c","Jh","Ts"),1):
            f["table"][f"board.{k}"]=fixture.value(card)
        for row in f["seats"]:
            row["bet"]=fixture.value(0) if pot==69 else fixture.value(None,"unknown")
            row["stack"]=fixture.value(2415 if pot==69 else 2367)
            row["reference"]=dict(metric="test",samples=30)
        return f

    def show(self,frame):
        self.now=frame["capture_ns"]+1000
        before=deepcopy(frame)
        fixture.display(self.view,frame,analysis=dict(candidate_order=[["fold"]]))
        self.assertEqual(frame,before)

    def seat(self,k):
        return [x.get() for x in self.view.values[self.view.seat_order.index(k)]]

    def test_flop_5730_and_5809_without_street_or_hand(self):
        for i,pot in [(5730,69),(5809,522)]:
            self.show(self.frame(i,pot=pot))
            self.assertIn("6c Jh Ts",self.view.header_cells[1].get())
            self.assertEqual(self.view.header_cells[2].get(),f"总底池 {pot}")
            self.assertIn("6",self.view.header_cells[3].get())
            self.assertEqual(self.seat(5)[2:5],["2415" if i==5730 else "2367","无","—"])
            self.assertEqual(self.view.advice.get(),"")
            self.assertFalse(self.history.saved)
            self.assertFalse(self.history.grey)
            self.assertIsNone(self.history.hand)
            self.assertFalse(self.view.stable.accepted)

    def test_unchanged_frame_does_not_blank_then_repaint(self):
        self.show(self.frame(1))
        cells=[*self.view.header_cells,*(c for row in self.view.values for c in row)]
        counts=[c.changes for c in cells]
        for i in range(2,22):
            self.show(self.frame(i))
        self.assertEqual(counts,[c.changes for c in cells])

    def test_no_previous_bet_or_inferred_old_seat(self):
        self.show(self.frame(1,"ok","bound","flop"))
        self.assertTrue(self.history.saved)
        data=self.frame(2,"key_field_unconfirmed","bound",None)
        data["seats"][4]["bet"].update(status="known",source="hand_ledger",value=400)
        data["seats"][4]["stack"].update(status="known",frame="old",value=99999)
        data["seats"][4]["squid"].update(status="known",source="squid86",value="present")
        self.show(data)
        self.assertNotIn("400",self.seat(5)[1])
        self.assertNotIn("99999",self.seat(5)[2])
        self.assertNotIn("有",self.seat(5)[3])
        self.assertEqual(self.seat(8)[2],"2415")
        self.assertFalse(self.history.saved)
        self.view.hold187(street=True)
        self.assertEqual(self.seat(8)[1:4],["—","—","—"])

    def test_unbound_expiry_does_not_refresh_on_revoke(self):
        f=self.frame(1)
        f["valid_until_ns"]=f["capture_ns"]+125_000_000
        self.show(f)
        self.view.revoke186(frozenset(),hide_pot=False)
        self.assertEqual(self.seat(5)[1:4],["0","2415","无"])
        self.assertEqual(self.view.expire187(self.now),f["valid_until_ns"])
        self.assertIsNone(self.view.expire187(f["valid_until_ns"]))
        self.assertEqual(self.seat(5)[1:4],["—","—","—"])
        self.assertNotIn("6c",self.view.head.get())

    def test_bad_source_invalid_frame_and_settlement_do_not_pass(self):
        for rejected in (dict(surface="lobby"),dict(current=False),dict(status="layout_mismatch"),
                         dict(state_status="expired"),dict(state_status="settlement_candidate"),
                         dict(state_status="hand_settled")):
            self.view.reset187()
            self.show(self.frame(1))
            self.show(dict(self.frame(2),**rejected))
            self.assertEqual(self.seat(5)[1:4],["—","—","—"])
            self.assertNotIn("6c",self.view.head.get())
