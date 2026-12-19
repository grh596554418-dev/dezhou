from unittest import TestCase
from poker_ai_pro.live_g54 import resolve_equal_price_ties,LivePrefix
from types import SimpleNamespace


class ClockwiseActionsTest(TestCase):
    def test_only_same_price_ties_reorder(self):
        events=[dict(frame=10,street="flop",seat=s,kind="check",amount=0,basis="text") for s in (3,8)]
        fixed,unresolved=resolve_equal_price_ties(events,[10],{1,3,8},1,3)
        self.assertEqual([e["seat"] for e in fixed],[8,3])
        self.assertFalse(unresolved)
        fixed,unresolved=resolve_equal_price_ties([events[0],dict(events[1],kind="raise")],
                                                  [10],{1,3,8},1,3)
        self.assertEqual(unresolved,{10})

    def test_ribbon_without_amount_reconciles_at_next_street(self):
        def row(frame,street,pot,base,bets,stacks,labels):
            return dict(frame=frame,street=street,pot=pot,collected=base,
                        contributions=(*bets,0,0,0,0,0,0,0) if bets is not None else None,
                        stack_candidates=(*stacks,None,None,None,None,None,None,None),
                        action_labels=(*labels,None,None,None,None,None,None,None),board=())
        first=row(10,"preflop",15,6,(3,6),(94,91),(None,None))
        raised=row(11,"preflop",24,6,(12,6),(85,91),("raise",None))
        text=row(12,"preflop",24,6,None,(85,91),("raise","call"))
        flop=row(13,"flop",30,30,(0,0),(85,85),(None,None))
        prefix=LivePrefix()
        prefix.hand="test"
        prefix.rows=[first,raised,text,flop]
        state=SimpleNamespace(hand_id="test",street="flop",dealer=1,pot=30,contributions=flop["contributions"])
        route=prefix.actions(state,{1:"BTN",2:"BB"})
        self.assertEqual([(a.kind,a.amount) for a in route],[("raise",9),("call",6)])
        self.assertEqual(route[1].evidence,"11:13:closing_call_at_street_change")
