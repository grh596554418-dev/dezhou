from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase

from poker_ai_pro.observation import Field
from poker_ai_pro.route242 import final_raise_fold, flop_boundary
from tests.test_reveal208 import sample


def reveal():
    events = []
    for n in range(4):
        o,s = sample(n)
        if n==2:
            o.fields["hero.to_act"] = Field(True,1)
            s = replace(s,status="awaiting_confirmation")
        if n==3:
            o.fields["hand.action_labels"] = Field(("check",)+(None,)*8,1)
            o.fields["hero.to_act"] = Field(False,1)
        events.append((n,o,s))
    return events


class Order242(TestCase):
    def test_first_check_must_be_directly_observed(self):
        self.assertEqual(flop_boundary(reveal()),"observed_first_check242")
        for k,v in (("seat.5.stack",1000),("seat.2.bet",1),("hero.2","Js"),("pot.total",None),
                    ("hand.external_transfers",True),("dealer",1)):
            events = reveal()
            events[2][1].fields[k] = Field(v,1)
            self.assertIsNone(flop_boundary(events))
        events = reveal()
        events[-1][1].fields["hand.action_labels"] = Field((None,)*9,1)
        self.assertIsNone(flop_boundary(events))

    def test_layout_exception_requires_closed_preflop_and_continuity(self):
        events = [(i,o,s) for i,(o,s) in enumerate(map(sample,range(4)))]
        events[0][1].fields["hand.action_labels"] = Field((None,)*8+("check",),1)
        _,o,s = events[0]
        blank = replace(o,status="table_layout_unconfirmed",capture_ns=350_000_000,
                        fields={k:v for k,v in o.fields.items() if k.startswith(("board.","hero.","dealer"))})
        gap = (1,blank,replace(s,status=blank.status))
        rows = [events[0],gap,*[(i+1,o,s) for i,o,s in events[1:]]]
        self.assertEqual(flop_boundary(rows),"closed_preflop_blank_layout242")
        self.assertIsNone(flop_boundary([rows[0],*rows[2:]]))
        blank.fields["seat.5.bet"] = Field(3,1)
        self.assertIsNone(flop_boundary(rows))

    def test_tied_raise_needs_matching_stack_and_next_actor(self):
        paid = (10,0,0,0,0,0,0,0,10)
        prev = dict(frame=10,street="flop",capture_ns=500,ttl_ns=100,identity230=("a",),
                    epochs230=(),exclude230=False,all_in220=(),board=("Qs","2s","Ad"),
                    contributions=paid,collected=30,pot=50,folded217=(),stack_candidates=(100,)*9,
                    action_labels=("bet",)+(None,)*7+("call",))
        now = dict(prev,frame=11,capture_ns=550,pot=90,contributions=(*paid[:7],40,10),
                   folded217=(5,),stack_candidates=(100,)*7+(60,100),
                   action_labels=(None,)*4+("fold",None,None,"raise","call"))
        events = [dict(frame=f,street="flop",kind=k,seat=n,amount=a,basis="text") for f,k,n,a in
                  [(10,"call",9,10),(11,"fold",5,0),(11,"raise",8,40)]]
        def test(row,seats=(1,5,8,9)):
            return final_raise_fold([prev,row],events,{11},SimpleNamespace(hero_to_act=True,street="flop"),seats)
        result,ties = test(now)
        self.assertEqual([x["seat"] for x in result],[9,8,5])
        self.assertFalse(ties)
        self.assertTrue(test(now,(1,5,6,8,9))[1])
        for edit in (dict(stack_candidates=(100,)*9), dict(capture_ns=600),
                     dict(contributions=None),dict(pot=89),dict(folded217=()),dict(exclude230=True)):
            self.assertTrue(test(dict(now,**edit))[1])
