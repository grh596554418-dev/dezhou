"""Desktop display-only carryover. No live capture or persisted database."""
from copy import deepcopy
import os
from unittest import TestCase, skipUnless

from poker_ai_pro.offline_review.display187 import GREY, POT, COUNTER
from poker_ai_pro.offline_review.readouts import TableReadouts
from poker_ai_pro.seat_rules import CLOCKWISE_SEATS
from tests import test_readouts186 as fixture


class Display187(TestCase):
    def setUp(self):
        tmp = fixture.Readouts186()
        tmp.setUp()
        self.v = tmp.v
        self.now = 0
        self.v.enable187(clock=lambda:self.now)
        self.cache = self.v.history187
        self.row = self.v.values[1]  # seat 9
        self.show(1)

    def show(self, index, *, state="ok", seat=None, hand="hand", street="flop",
             confirmed=(), **kwargs):
        data = fixture.frame(index,**kwargs)
        if seat:
            data["seats"][8].update(seat)
        data["boundary"] = ("desktop",data["boundary"][1],hand,street)
        data["state_status"] = state
        before = deepcopy(data)
        self.now = data["capture_ns"]+10_000_000
        fixture.display(self.v,data,confirmed=confirmed)
        self.assertEqual(data,before)
        return data

    def text(self):
        return tuple(var.get() for var in self.row[1:4])

    def writes(self):
        return [v.changes for row in self.v.values for v in row]

    def test_mask_stays_visible_only_until_original_deadline(self):
        old = self.writes()
        for n in range(15):
            self.now += 100_000_000
            self.v.revoke186({9})
            self.assertEqual(self.v.expire187(self.now),2_100_000_000)
            self.assertEqual(self.cache.grey,{(9,"bet"),(9,"stack"),POT})
        self.assertEqual(self.text(),("12","88","无"))
        self.assertEqual(self.writes(),old)
        self.assertIsNone(self.v.expire187(2_100_000_000))
        self.assertEqual(self.text(),("—","—","—"))
        self.assertFalse(self.cache.grey)
        self.assertIn("灰色",self.v.source.get())

    def test_animation_does_not_enter_evidence_or_advice(self):
        self.v.advice.set("old")
        self.v.hold187()
        self.assertEqual(self.v.advice.get(),"")
        self.assertTrue(all(b.state=="disabled" for b in self.v.buttons))
        before = self.writes()
        for i in range(2,11):
            self.show(i,bet=12+i,stack=88-i, badge="absent" if i%2 else "present")
            self.assertEqual(self.text(),("12","88","无"))
            self.assertEqual({(9,"bet"),(9,"stack"),(9,"squid")},self.cache.grey)
            self.assertIsNone(self.v.stable.accepted[9,"stack"]["value"])
        self.assertEqual(before,self.writes())
        self.show(11,bet=22,stack=78,badge="present")
        self.assertEqual(self.text(),("22","78","有"))
        self.assertFalse(self.cache.grey)
        self.show(12,bet=31,stack=69,badge="present",confirmed=((9,"bet"),(9,"stack")))
        self.assertEqual(self.text(),("31","69","有"))

    def test_missing_only_one_column_expires_no_refresh(self):
        for i in range(2,21):
            self.show(i,seat=dict(stack=fixture.value(None,"unknown")))
        self.assertEqual(self.cache.grey,{(9,"stack")})
        self.assertEqual(self.v.expire187(2_100_000_000),4_000_000_000)
        self.assertEqual(self.text(),("12","—","无"))
        self.assertNotIn((9,"stack"),self.cache.saved)

    def test_street_withdraws_bets_and_pot_together_not_stacks(self):
        self.v.hold187(street=True)
        self.assertEqual(self.text(),("—","88","无"))
        self.assertNotIn(POT,self.cache.saved)
        self.assertIn(COUNTER,self.cache.grey)
        self.show(2,street="turn",bet=0)
        self.assertEqual(self.text(),("0","88","无"))
        self.assertFalse(self.cache.grey)

    def test_settlement_latch_until_next_hand_and_deadline(self):
        self.show(2,state="settlement_candidate",hand=None,street=None)
        self.show(3,state="amount_unconfirmed",bet=0,stack=999)
        self.assertEqual(self.text(),("12","88","无"))
        self.show(4,state="hand_settled",hand=None,street=None)
        self.show(5,bet=0,stack=999)
        self.assertEqual(self.text(),("12","88","无"))
        self.v.expire187(2_100_000_000)
        self.assertEqual(self.text(),("—","—","—"))
        self.show(23,hand="next",bet=0,stack=999)
        self.assertEqual(self.text(),("0","999","无"))

    def test_new_occupant_hand_table_gap_or_lobby_do_not_reuse_text(self):
        self.v.hold187()
        self.v.forget187([9])
        self.assertEqual(self.text(),("—","—","—"))
        self.assertEqual(self.v.values[2][2].get(),"200")
        self.show(2,hand="new",seat=dict(stack=fixture.value(None,"unknown")))
        self.assertEqual(self.row[2].get(),"—")
        self.show(3,room="newroom",seat=dict(bet=fixture.value(None,"unknown")))
        self.assertEqual(self.row[1].get(),"—")
        self.v.reset187()
        self.assertFalse(self.cache.saved)
        self.assertFalse(self.cache.grey)
        self.assertEqual(self.row[0].get(),"P9")

    def test_old_frame_and_supplied_short_expiry(self):
        bad = fixture.frame(2)
        bad["valid_until_ns"] = 250_000_000
        self.now = 210_000_000
        fixture.display(self.v,bad)
        self.assertEqual(self.v.expire187(self.now),250_000_000)
        self.now = 250_000_000
        fixture.display(self.v,bad)
        self.assertEqual(self.text(),("—","—","—"))

    @skipUnless(os.environ.get("POKER_TEST_TK")=="1","hidden Tk needed")
    def test_grey_color_and_original_style_restore(self):
        import tkinter as tk
        root = tk.Tk()
        root.withdraw()
        self.addCleanup(root.destroy)
        v = TableReadouts(root,lambda n:None,position_ante=3,seat_order=CLOCKWISE_SEATS)
        v.enable187(clock=lambda:self.now)
        fixture.display(v,fixture.frame(1))
        btn = v._labels187[9,"stack"]
        self.assertNotEqual(str(btn.cget("foreground")),GREY)
        v.revoke186({9})
        self.assertEqual(str(btn.cget("foreground")),GREY)
        self.assertEqual(str(v._labels187[POT].cget("foreground")),GREY)
        self.assertNotEqual(str(v._labels187[8,"stack"].cget("foreground")),GREY)
        self.now=210_000_000
        fixture.display(v,fixture.frame(2))
        self.now=310_000_000
        fixture.display(v,fixture.frame(3))
        self.assertNotEqual(str(btn.cget("foreground")),GREY)
