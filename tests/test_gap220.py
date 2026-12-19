"""Only seats already unable to act can stop supplying stack evidence."""
from dataclasses import replace
from unittest import TestCase

from poker_ai_pro.live_g54 import LivePrefix, closing_call
from poker_ai_pro.observation import Field
from tests.test_live87 import add, posts, POSITIONS
from tests.test_reveal208 import sample


def reveal(kind, *, change=None):
    prefix = LivePrefix()
    for i in range(4):
        o,s = sample(i)
        fields = dict(o.fields)
        amount = 0 if i == 0 and kind == "all" else None
        fields["seat.9.stack"] = Field(amount,.95)
        s = replace(s, stacks=s.stacks[:-1]+(amount,))
        if kind == "empty":
            fields.update({"seat.9.occupied":Field(False,.98), "seat.9.bet":Field(0,.95),
                           "pot.total":Field(75,.95), "pot.collected":Field(27 if not i else 75,.96)})
            s = replace(s, seats=s.seats[:-1]+(False,),pot=75,contributions=s.contributions[:-1]+(0,))
        if kind == "all":
            s = replace(s,all_in220=(9,))
        if kind=="fold" or (kind=="late" and i):
            s = replace(s,folded217=(9,))
        if kind in ("bound","other") and i==3:
            s = replace(s,prior_folds220=("0" if kind=="bound" else "different",(9,)))
        if change and i==1:
            fields[change[0]]=Field(change[1],.98)
        prefix.capture(i,replace(o,fields=fields),s)
    return prefix


class Gap220(TestCase):
    def test_earlier_confirmed_dead_money_not_reliant_on_stack(self):
        for kind in ("empty","fold","bound","all"):
            with self.subTest(kind=kind):
                prefix=reveal(kind)
                self.assertFalse(prefix.blocked_reason)
                self.assertTrue(prefix.timeline207.events[0]["recovered"])
                self.assertEqual(prefix.rows[0]["contributions"][-1],0 if kind=="empty" else 6)
                self.assertEqual(prefix.rows[-1]["pot"],75 if kind=="empty" else 81)

    def test_right_boundary_cannot_retroactively_confirm_a_fold(self):
        for kind in ("other","late","unknown"):
            self.assertTrue(reveal(kind).blocked_reason)
        for kind,change in (("all",("seat.9.stack",1)),("empty",("seat.9.occupied",True)),
                            ("fold",("seat.1.stack",1211)),("fold",("seat.3.bet",1)),
                            ("fold",("hand.side_pot",True)),("fold",("pot.total",80))):
            self.assertTrue(reveal(kind,change=change).blocked_reason)

    def test_fast_raise_and_call_ignore_only_previously_folded_player(self):
        for hidden in (5,4):
            p=posts()
            add(p,11,(6,3,0,0,0),(None,None,None,None,"fold"),hidden=5)
            s=add(p,12,(6,3,18,18,0),(None,None,"call","raise","fold"),hidden=hidden)
            route=p.actions(s,POSITIONS)
            if hidden==5:
                self.assertEqual([(a.seat,a.kind) for a in route],[(5,"fold"),(4,"raise"),(3,"call")])
            else:
                self.assertEqual(route[0].kind,"unknown")

    def test_closing_payment_requires_active_stack_and_all_in_proof(self):
        bets=(6,18,3,6)+(0,)*5
        a=dict(frame=5,street="flop",pot=80,contributions=bets,
               stack_candidates=(30,40,0,55)+(None,)*5,all_in220=(3,))
        b=dict(frame=6,street="turn",pot=92,collected=92,contributions=(0,)*9,
               stack_candidates=(18,40,None,12)+(None,)*5)
        self.assertEqual(closing_call(a,b,{1,2,3},bets).amount,12)
        self.assertIsNone(closing_call(dict(a,all_in220=()),b,{1,2,3},bets))
        self.assertIsNone(closing_call(a,b,{1,2,3,4},bets))

    def test_short_missing_frame_is_still_unverified(self):
        p=posts()
        add(p,12,(6,3,0,0,0),(None,)*5)
        self.assertTrue(p.blocked_reason)
