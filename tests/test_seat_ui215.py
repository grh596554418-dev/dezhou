"""Display-only seat roles in clockwise order, also between decisions."""
import os
from types import SimpleNamespace
from unittest import TestCase, skipUnless

from poker_ai_pro.observation import Field, Observation
from poker_ai_pro.offline_review.panel import Panel
from poker_ai_pro.offline_review.readouts import HandPositions, TableReadouts
from poker_ai_pro.participants215 import DisplayState
from poker_ai_pro.seat_rules import CLOCKWISE_SEATS
from poker_ai_pro.state import TableState
from tests.test_readouts186 import frame
from tests.test_view161 import Cell


class SeatUI215(TestCase):
    def setUp(self):
        p = self.panel = Panel.__new__(Panel)
        p.seat_state215 = DisplayState()
        p.seat_positions215 = HandPositions(3)
        p.desktop = p.playing = p.training_advice = True
        p.confirmed_readings = ()
        p.identities = SimpleNamespace(can_edit=lambda _: True,
                                       display_labels=lambda: tuple(map(str,range(1,10))))
        p.readouts = SimpleNamespace(update=lambda r,*a,**kw: setattr(self,"shown",r))

    def observe(self, i, fold=None, hand="A", street="preflop"):
        r = frame(i)
        r.update(boundary=("desktop","T",hand,street),current=True)
        r["table"]["pot.collected"]["value"] = 27
        o = Observation(r["frame"],"desktop",r["capture_ns"],"test",{
            "hand.action_labels":Field(tuple("fold" if s==fold else None for s in range(1,10)),.95)})
        state = TableState(i,"ok",o.frame_id,"T",hand,street,1,stacks=(200,)*9,
                           seats=(True,)*9,hero_to_act=False)
        payload = dict(table_readings=r)
        self.panel._observe_seats215(payload,o,state)
        self.panel._write_readouts(payload)
        return self.shown

    def test_non_actor_fold_street_reset_and_expiry(self):
        self.assertEqual(self.observe(1,9)["statuses215"][8],"folded")
        self.assertEqual(self.observe(2,street="flop")["statuses215"][8],"folded")
        current = self.observe(3,hand="B")
        self.assertEqual(current["statuses215"][8],"active")
        self.panel._write_readouts(dict(table_readings=current,status=dict(reason="expired_or_stale_frame")))
        self.assertEqual(self.shown,{})
        self.observe(4,9,hand="B")
        self.panel._reset_seats215()
        self.assertEqual(self.observe(5,hand="B")["statuses215"][8],"active")

    def test_only_current_verified_snapshot_overrides_direct_labels(self):
        statuses = ["active"]*8+["folded"]
        record = dict(complete=True,hand_id="A",folded=[9],all_in=[],statuses=statuses)
        self.panel.training_result = dict(ledger_status="READY",input_snapshot=dict(
            state=dict(evidence="live:2"),replay=dict(participants215=record)))
        self.assertEqual(self.observe(1)["statuses215"][8],"active")
        self.assertEqual(self.observe(2)["statuses215"][8],"folded")
        self.assertEqual(self.observe(3)["statuses215"][8],"folded")

    def test_clockwise_status_column(self):
        v = TableReadouts.__new__(TableReadouts)
        v.seat_order = CLOCKWISE_SEATS
        v.statuses215 = [Cell() for _ in CLOCKWISE_SEATS]
        v._statuses215(self.observe(1,9)["statuses215"])
        self.assertEqual(v.statuses215[1].get(),"弃牌")
        self.assertEqual(v.statuses215[0].get(),"在局")
        v.hold187(street=True)
        self.assertEqual([c.get() for c in v.statuses215],["—"]*9)

    @skipUnless(os.environ.get("POKER_TEST_TK")=="1","hidden Tk")
    def test_fixed_width_status_and_clear(self):
        import tkinter as tk
        root = tk.Tk()
        root.withdraw()
        self.addCleanup(root.destroy)
        v = self.panel.readouts = TableReadouts(root,lambda _:None,seat_order=CLOCKWISE_SEATS,position_ante=3)
        self.shown = None
        sizes = []
        for i,expected in enumerate(("弃牌","在局"),1):
            self.observe(i,9 if i==1 else None,hand=str(i))
            root.update_idletasks()
            self.assertEqual(v.statuses215[1].get(),expected)
            sizes.append((v.frame.winfo_reqwidth(),v.frame.winfo_reqheight()))
        self.assertEqual(sizes[0],sizes[1])
        v.update({},lambda _:False)
        self.assertEqual(v.statuses215[1].get(),"—")
