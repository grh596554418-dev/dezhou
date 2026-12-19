"""Desktop repaint and repeated OCR, isolated from the live capture."""
import os
from unittest import TestCase, skipUnless

from poker_ai_pro.offline_review.readouts import TableReadouts, StableReadings
from poker_ai_pro.seat_rules import CLOCKWISE_SEATS
from tests.test_view161 import Cell


class Button:
    def __init__(self):
        self.writes = 0
        self.state = "disabled"

    def configure(self,*,state):
        self.state = state
        self.writes += 1

    def cget(self,key):
        return self.state


def value(n,status="known"):
    return dict(value=n,status=status)


def frame(i,bet=12,stack=88,badge="absent",room="T"):
    table = {"hero.1":value("Ah"), "hero.2":value("Kc"), "dealer":value(1),
             "pot.total":value(30), "pot.collected":value(18), "squid.remaining":value(6)}
    table.update({f"board.{k}":value(False) for k in range(1,6)})
    seats = [dict(seat=k,identity=None,reference=None,bet=value(0),stack=value(200),
                  squid=value("absent")) for k in range(1,10)]
    seats[8].update(bet=value(bet),stack=value(stack),squid=value(badge))
    return dict(frame=f"live:{i}",surface="table",boundary=("desktop",room,"hand","flop"),
                capture_ns=i*100_000_000,valid_until_ns=(i+20)*100_000_000,
                table=table,seats=seats,occupied=(True,)*9)


def display(view,data,*,confirmed=(),analysis=None):
    view.update(data,lambda seat:True,analysis=analysis,confirmed=confirmed,continuous=True,
                identity_labels=tuple(f"P{i}" for i in range(1,10)),hide_pending=True)


class Readouts186(TestCase):
    def setUp(self):
        v = self.v = TableReadouts.__new__(TableReadouts)
        v.header_cells = [Cell() for _ in range(4)]
        v.head,v.source,v.advice = Cell(),Cell(),Cell()
        v.seat_order = CLOCKWISE_SEATS
        v.values = [[Cell() for _ in range(5)] for _ in range(9)]
        v.buttons = [Button() for _ in range(9)]
        v.stable = StableReadings()
        v.hand_positions = None
        self.cells = v.values[1]  # internal seat 9
        display(v,frame(1))

    def text(self):
        return [c.get() for c in self.cells]

    def writes(self):
        v = self.v
        return [c.changes for c in [v.head,v.source,v.advice,*v.header_cells,
                *(c for row in v.values for c in row)]]+[b.writes for b in v.buttons]

    def test_stable_frames_have_no_widget_writes(self):
        before = self.writes()
        for i in range(2,100):
            display(self.v,frame(i))
        self.assertEqual(before,self.writes())
        self.assertEqual(self.v.advice.get(),"")

    def test_alternating_badges_amounts_and_stack_animation(self):
        for i in range(2,12):
            changed = i%2==0
            data = frame(i,18 if changed else 12,80-i,"present" if changed else "absent")
            data["table"]["squid.remaining"]=value(5 if changed else 6)
            data["occupied"] = (True,)*8 + (None if changed else True,)
            display(self.v,data)
            self.assertEqual(self.text()[1:4],["待确认"]*3)
            self.assertEqual(self.v.header_cells[3].get(),"剩余鱿鱼 待确认")
            self.assertEqual(data["seats"][8]["bet"]["status"],"known")
        self.assertEqual([c.changes for c in self.cells[1:4]],[2]*3)
        display(self.v,frame(12,12,69))
        self.assertEqual(self.text()[1:4],["12","69","无"])

    def test_conflict_missing_and_repeated_frame_never_show_old_digits(self):
        for i,status in enumerate(("unknown","provisional","conflict","unknown"),2):
            data = frame(i)
            data["seats"][8]["bet"] = value(33,status)
            display(self.v,data)
            self.assertEqual(self.cells[1].get(),"待确认")
        for _ in range(4):
            display(self.v,frame(6,33))
            self.assertEqual(self.cells[1].get(),"待确认")
        display(self.v,frame(7,33))
        self.assertEqual(self.cells[1].get(),"33")

    def test_fresh_confirmed_action_bypasses_wait_except_wrong_debit(self):
        keys = ("pot.total",(9,"bet"),(9,"stack"))
        display(self.v,frame(2,22,78),confirmed=keys)
        self.assertEqual(self.text()[1:3],["22","78"])
        display(self.v,frame(3,32,77),confirmed=keys)
        self.assertEqual(self.text()[1:3],["32","待确认"])
        display(self.v,frame(4,32,68))
        display(self.v,frame(5,32,68))
        self.assertEqual(self.text()[1:3],["32","68"])

    def test_revoke_touches_only_necessary_cells_and_does_not_extend_clock(self):
        v = self.v
        data = frame(2)
        data["seats"][0]["squid"].update(source="squid101",value="present")
        data["seats"][1]["reference"] = dict(metric="R",samples=5)
        display(v,data,analysis=dict(candidate_order=[["call"]],call_cost=12))
        self.assertIn("跟注",v.advice.get())
        deadline = v.stable.valid_until_ns
        v.revoke186(frozenset([9]))
        writes = self.writes()
        v.revoke186(frozenset([9]))
        self.assertEqual(self.writes(),writes)
        self.assertEqual(v.stable.valid_until_ns,deadline)
        self.assertEqual(self.text(),["P9","待确认","待确认","无","—"])
        self.assertEqual(v.values[0][3].get(),"待确认")
        self.assertEqual(v.values[-1][4].get(),"—")
        self.assertEqual(v.advice.get(),"")
        self.assertEqual([c.changes for c in v.header_cells],[1,1,2,1])
        self.assertTrue(all(b.state=="disabled" for b in v.buttons))
        self.assertTrue(all(r[0].changes==1 for r in v.values))
        self.assertTrue(all(r[1].changes==1 for r in v.values if r is not self.cells))

    def test_repeated_partial_revoke_cannot_restore_an_unchanged_stale_value(self):
        for i in range(2,8):
            self.v.revoke186(frozenset([9]))
            display(self.v,frame(i))
            self.assertEqual(self.text()[1:3],["待确认","待确认"])
        self.assertEqual(self.cells[1].changes,2)
        display(self.v,frame(8))
        self.assertEqual(self.text()[1:3],["12","88"])

    def test_stack_still_showing_pre_action_amount_is_withdrawn(self):
        keys = ("pot.total",(9,"bet"),(9,"stack"))
        display(self.v,frame(2,22,88),confirmed=keys)
        self.assertEqual(self.text()[1:3],["22","待确认"])

    def test_unconfirmed_board_pixels_touch_only_board(self):
        before = [c.changes for row in self.v.values for c in row]
        deadline = self.v.stable.valid_until_ns
        self.v.hide_board186()
        self.v.hide_board186()
        self.assertEqual([c.changes for c in self.v.header_cells],[1,2,1,1])
        self.assertEqual(self.v.header_cells[1].get(),"公共牌 待确认")
        self.assertEqual(before,[c.changes for row in self.v.values for c in row])
        self.assertEqual(deadline,self.v.stable.valid_until_ns)
        display(self.v,frame(2))
        self.assertNotIn("待确认",self.v.header_cells[1].get())

    def test_vacancy_expiry_boundary_and_undo(self):
        data = frame(2)
        data["occupied"] = (True,)*8 + (False,)
        display(self.v,data)
        self.assertEqual(self.text()[1:],["—"]*4)
        display(self.v,frame(3,4,57,"present","B"))
        self.assertEqual(self.text()[1:4],["4","57","有"])
        display(self.v,dict(frame(4),valid_until_ns=200_000_000),analysis=dict(call_cost=13))
        self.assertEqual(self.text(),["P9"]+["—"]*4)
        self.assertEqual(self.v.advice.get(),"")
        self.assertEqual(self.v.buttons[1].state,"disabled")
        self.assertFalse(self.v.stable.accepted)

    @skipUnless(os.environ.get("POKER_TEST_TK")=="1","Tk desktop")
    def test_fixed_row_geometry(self):
        import tkinter as tk
        root = tk.Tk()
        root.withdraw()
        self.addCleanup(root.destroy)
        v = TableReadouts(root,lambda seat:None,seat_order=CLOCKWISE_SEATS,position_ante=3)
        sizes = []
        for i in range(1,6):
            display(v,frame(i),analysis=dict(missing=["hero.call_cost"]*(1 if i%2 else 20)))
            root.update_idletasks()
            sizes.append((v.frame.winfo_reqwidth(),v.frame.winfo_reqheight(),v.frame.grid_bbox(1,4)))
        self.assertEqual(len(set(sizes)),1)
