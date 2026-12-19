from dataclasses import replace
from unittest import TestCase
from poker_ai_pro.money137 import closing_wager228
from poker_ai_pro.observation import Field
from poker_ai_pro.live_g54 import LivePrefix
from tests.test_reveal208 import sample


class Closing228(TestCase):
    def setUp(self):
        self.o, s = sample(0)
        self.prior = replace(s, contributions=(3,)+(6,)*8,pot=78,valid_until_ns=2000000000,
                             stacks=(1213,)+(1210,)*8,evidence="prior")

    def check(self,pot=81,prior=None):
        return closing_wager228(prior or self.prior,self.o,"a","preflop",(None,)*9,
                                 (1210,)*9,(True,)*9,pot,27,{})

    def test_single_call(self):
        self.assertEqual(self.check(),(6,)*9)
        self.assertIsNone(self.check(82))
        self.assertIsNone(self.check(prior=replace(self.prior,stacks=(1213,1211)+(1210,)*7)))
        self.assertIsNone(self.check(prior=replace(self.prior,hand_id="b")))

    def test_cross_collection(self):
        for label in ("call",None):
            p = LivePrefix()
            self.o.fields.update({"pot.total":Field(78,.95),"seat.1.stack":Field(1213,.95),
                                  "seat.1.bet":Field(3,.95),
                                  "hand.action_labels":Field((label,)+(None,)*8,.95)})
            p.capture(0,self.o,replace(self.prior,evidence="0"))
            for i in range(1,4):
                p.capture(i,*sample(i))
            self.assertEqual(p.blocked_reason is None,label=="call")
