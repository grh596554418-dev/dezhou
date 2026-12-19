from dataclasses import replace
from unittest import TestCase
from poker_ai_pro.effective230 import effective
from poker_ai_pro.live_g54 import LivePrefix
from poker_ai_pro.observation import Field
from tests.test_reveal208 import sample


class Effective230(TestCase):
    def proof(self, debit=0, epochs=(0,)*10, side=False):
        p = LivePrefix()
        for i in range(10):
            o,s=sample(0)
            o=replace(o,capture_ns=500000000*i,frame_id=str(i))
            s=replace(s,evidence=str(i))
            if i>=2:
                o.fields["seat.2.stack"]=Field()
                s=replace(s,stacks=(1210,None)+(1210,)*7)
            if i==9:
                o.fields["hand.side_pot"]=Field(side,1)
                o.fields["seat.2.bet"]=Field(6+debit,1)
                o.fields["pot.total"]=Field(81+debit,1)
                s=replace(s,contributions=(6,6+debit)+(6,)*7,pot=81+debit)
            p.capture(i,o,s,generations=epochs if i==9 else (0,)*10)
        return p.stack_evidence(s,(),{1,2})

    def test_unchanged_and_debit(self):
        self.assertEqual(self.proof()[2]["amount"],1210)
        self.assertEqual(self.proof(50)[2]["amount"],1160)

    def test_side_pot_all_in_and_replacement(self):
        self.assertFalse(self.proof(1210))
        self.assertFalse(self.proof(side=True))
        self.assertFalse(self.proof(epochs=(1,)*10))

    def test_per_opponent_cap(self):
        _,s=sample(0)
        s=replace(s,stacks=(1000,5000,600)+(200,)*6,contributions=(0,)*9)
        caps=effective(s,{1,2,3,4},{4})
        self.assertEqual(caps,{"2":dict(street_cap=1000,covers=True),"3":dict(street_cap=600,covers=False)})
        self.assertEqual(s.stacks[1],5000)
