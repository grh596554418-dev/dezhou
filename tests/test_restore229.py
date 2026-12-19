from dataclasses import replace
from unittest import TestCase
from poker_ai_pro.observation import Field
from poker_ai_pro.live_g54 import LivePrefix
from tests.test_reveal208 import sample


class Recovery229(TestCase):
    def feed(self, p, i, pot, debit, bad=False):
        o,s=sample(0)
        stacks=(1210-debit,)+(1210,)*8
        bets=(6+debit,)+(6,)*8
        o=replace(o,frame_id=str(i),capture_ns=i*400000000)
        o.fields["pot.total"]=Field(pot,.95)
        o.fields["seat.1.stack"]=Field(stacks[0],.95)
        o.fields["seat.1.bet"]=Field() if bad else Field(bets[0],.95)
        s=replace(s,evidence=str(i),pot=None if bad else pot,stacks=stacks,
                  contributions=None if bad else bets,status="amount_unconfirmed" if bad else "ok")
        p.capture(i,o,s)
        return o

    def test_wait_for_closure(self):
        p=LivePrefix()
        self.feed(p,0,81,0)
        o=self.feed(p,1,1,24,True)
        self.feed(p,2,1,24,True)
        self.assertIsNone(p.rows[-1]["pot"])
        self.feed(p,3,105,24)
        self.assertEqual(p.rows[1]["restored229"],(0,3))
        self.assertEqual(p.rows[2]["pot"],105)
        self.assertEqual(o.fields["pot.total"].value,1)

    def test_no_recovery_if_amount_could_be_real_or_chips_increase(self):
        for pot,debit in [(70,24),(1,36)]:
            p=LivePrefix()
            self.feed(p,0,81,0)
            self.feed(p,1,pot,debit,True)
            self.feed(p,2,105,24)
            self.assertIsNone(p.rows[1]["pot"])

    def test_confirm_collection(self):
        p=LivePrefix()
        self.feed(p,0,81,0)
        self.feed(p,1,7,0,True)
        for i in range(1,4):
            o,s=sample(i)
            p.capture(i+1,replace(o,capture_ns=o.capture_ns+400000000),s)
        self.assertEqual(p.rows[1]["pot"],81)
        self.assertIsNone(p.blocked_reason)

    def test_absent_and_conflicted_total_are_distinct(self):
        for reason, expected in [("missing",105),("ocr_conflict",None)]:
            p=LivePrefix()
            self.feed(p,0,81,0)
            o=self.feed(p,1,None,24,True)
            o.fields["pot.total"]=Field(reason=reason)
            self.feed(p,2,105,24)
            self.assertEqual(p.rows[1]["pot"],expected)
