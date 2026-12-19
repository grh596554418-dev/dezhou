from dataclasses import replace
from unittest import TestCase

from poker_ai_pro.money137 import fold_boundary224
from poker_ai_pro.observation import Field
from poker_ai_pro.live_g54 import LivePrefix
from tests.test_reveal208 import sample


class FoldBoundary224(TestCase):
    def setUp(self):
        o, s = sample(0)
        self.prior = replace(s, evidence="previous", valid_until_ns=2000000000)
        fields = dict(o.fields)
        for i in range(1,10):
            fields[f"seat.{i}.bet"] = Field()
        fields["seat.7.stack"] = Field()
        fields["hand.action_labels"] = Field((None,)*6+("fold",None,None),.98)
        self.o = replace(o, fields=fields)
        self.stacks = (1210,)*6+(None,1210,1210)
        self.seats = (True,)*6+(None,True,True)

    def proof(self, all_in=(), pot=81):
        return fold_boundary224(self.prior,self.o,"a","preflop",(None,)*9,self.stacks,
                                self.seats,pot,27,{},all_in)

    def test_no_inferred_fold_or_unverified_money(self):
        self.assertIsNone(self.proof(all_in={7}))
        self.assertIsNone(self.proof(pot=82))
        self.stacks=(1209,)+self.stacks[1:]
        self.assertIsNone(self.proof())
        self.stacks=(1210,)+self.stacks[1:]
        self.o.fields["hand.action_labels"]=Field((None,)*9,.97)
        self.assertIsNone(self.proof())

    def test_dead_money_survives_collection_without_observation_edits(self):
        bets, occupied = self.proof()
        self.assertTrue(occupied[6])
        left = replace(self.prior,evidence="0",seats=self.seats,stacks=self.stacks,
                       contributions=bets,folded217=(7,),fold_source224="previous")
        prefix = LivePrefix()
        prefix.capture(0,self.o,left)
        for i in range(1,4):
            o,s = sample(i)
            o.fields["seat.7.stack"]=Field(1,.99)
            o.fields["seat.7.occupied"]=Field(False,.99)
            prefix.capture(i,o,s)
        self.assertFalse(prefix.blocked_reason)
        self.assertIsNone(self.o.fields["seat.7.bet"].value)
        self.assertEqual(prefix.rows[0]["contributions"][6],6)
        self.assertEqual(sum(prefix.rows[-1]["contributions"]),0)
