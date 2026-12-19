from unittest import TestCase
from poker_ai_pro.live_g54 import closing_big_blind_check
from poker_ai_pro.offline_review.ranges import RouteAction
from poker_ai_pro.replay_actions import attach_wagers


class Phase3LedgerTest(TestCase):
    def test_unraised_big_blind_option_requires_complete_prefix_and_untouched_transition(self):
        paid=(6,6,6,0,0,0,0,0,0)
        stacks=(100,100,100,None,None,None,None,None,None)
        before=dict(street="preflop",frame=2342,pot=27,contributions=paid,stack_candidates=stacks,dealt=(1,2,3))
        after=dict(street="flop",frame=2346,pot=27,collected=27,contributions=(0,)*9,stack_candidates=stacks)
        route=[RouteAction("preflop",1,"call",6),RouteAction("preflop",2,"call",3)]
        act=closing_big_blind_check(before,after,{1,2,3},paid,3,route)
        self.assertEqual((act.kind,act.seat,act.amount),("check",3,None))
        self.assertIsNone(closing_big_blind_check(before,after,{1,2,3},paid,3,route[:1]))
        self.assertIsNone(closing_big_blind_check(before,dict(after,pot=28,collected=28),{1,2,3},paid,3,route))

    def test_call_then_raise_share_one_money_read_but_need_distinct_onsets(self):
        def case(raise_frame, caller_stack):
            call=dict(seat=3,kind="call",frame=1836,amount=None)
            raise_=dict(seat=2,kind="raise",frame=raise_frame,amount=None)
            old=dict(frame=1835,contributions=(0,0,0,36,36,0,0,0,0),pot=99,
                     stack_candidates=(1000,)*9)
            new=dict(frame=1839,contributions=(0,210,36,36,36,0,0,0,0),pot=345,
                     stack_candidates=(1000,790,caller_stack,1000,1000,1000,1000,1000,1000),
                     action_labels=(None,"raise","call",None,None,None,None,None,None))
            attach_wagers([call,raise_],{3:call,2:raise_},set(),old,new,{},recover_unlabeled=True)
            return call["amount"],raise_["amount"]
        self.assertEqual(case(1838,964),(36,210))
        self.assertIsNone(case(1836,964)[0])
        self.assertIsNone(case(1838,965)[0])

    def test_collection_payment_is_placed_before_later_fold_only_in_verified_interval(self):
        from poker_ai_pro.live_g54 import insert_street_closer
        initial=[RouteAction("preflop",5,"fold",evidence="842:842:action_text"),
                 RouteAction("preflop",2,"fold",evidence="851:851:action_text"),
                 RouteAction("flop",4,"check",evidence="855:855:action_text")]
        call=RouteAction("preflop",4,"call",246,evidence="850:854:closing_call_at_street_change")
        route=initial.copy()
        insert_street_closer(route,call,{1,2,3,4,5,6,7,8,9},8,6)
        self.assertEqual([a.seat for a in route],[5,4,2,4])
        route=initial.copy()
        call=RouteAction("preflop",4,"call",246,evidence="852:854:closing_call_at_street_change")
        insert_street_closer(route,call,{1,2,3,4,5,6,7,8,9},8,6)
        self.assertEqual([a.seat for a in route],[5,2,4,4])
