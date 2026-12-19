from types import SimpleNamespace
from unittest import TestCase
from poker_ai_pro.live_g54 import LivePrefix, hidden_auto_fold
from poker_ai_pro.offline_review.ranges import RouteAction


class VerifiedRecoveryTests(TestCase):
    def test_auto_fold_needs_two_banners_and_unchanged_money(self):
        bets=(0,0,0,6,0,0,0,0,0)
        before=dict(frame=11,street="preflop",contributions=bets,
                    stack_candidates=(100,100,100,94,100,100,100,100,100),
                    auto_play=(False,False,True,False,False,False,False,False,False))
        after=dict(before,frame=14)
        route=[RouteAction("preflop",4,"call",6,evidence="10:11:visual")]
        args=(route,{1,2,3,4},"preflop",2,4,14,bets)
        self.assertEqual(hidden_auto_fold([before,after],*args).seat,3)
        self.assertIsNone(hidden_auto_fold([before,dict(after,auto_play=None)],*args))
        self.assertIsNone(hidden_auto_fold([before,dict(after,stack_candidates=(100,100,99,94,100,100,100,100,100))],*args))
        self.assertIsNone(hidden_auto_fold([before,after],route,{1,2,3,4},"preflop",1,4,14,bets))

    def test_missing_stack_needs_two_stable_balanced_reads(self):
        p=LivePrefix()
        p.hand="a"
        wagers=(6,0,0,0,0,0,0,0,0)
        base=dict(street="preflop",contributions=wagers,stack_candidates=(94,)*9)
        p.rows=[dict(base,frame=f) for f in (10,11,12)]
        state=SimpleNamespace(hand_id="a",street="preflop",stacks=(None,)+(94,)*8,
                              contributions=wagers,seats=(True,)*9)
        self.assertEqual(p.stack_evidence(state,())[1]["frames"],[10,11,12])
        p.rows[0]["contributions"]=(0,)*9
        self.assertEqual(p.stack_evidence(state,()),{})

    def test_supplemental_stack_requires_same_street_wager_and_matching_read(self):
        prefix=LivePrefix()
        prefix.hand="h"
        wagers=(0,)*9
        common=dict(street="preflop",contributions=wagers,stack_candidates=(None,)*9)
        prefix.rows=[dict(common,frame=10),
                     dict(common,frame=11,stack_supplement=(4949,)+(None,)*8),
                     dict(common,frame=12,stack_supplement=(4949,)+(None,)*8)]
        state=SimpleNamespace(hand_id="h",street="preflop",stacks=(None,)*9,
                              contributions=wagers,seats=(True,)*9)
        self.assertEqual(prefix.stack_evidence(state,())[1]["amount"],4949)
        prefix.rows[1]["stack_supplement"]=(4948,)+(None,)*8
        self.assertEqual(prefix.stack_evidence(state,()),{})

    def test_locked_dealt_roster_resolves_unknown_but_not_vacant_seat(self):
        prefix=LivePrefix()
        prefix.hand="a"
        wagers=(0,)*9
        ready=dict(street="preflop",contributions=wagers,stack_candidates=(None,)*9,
                   stack_supplement=(1847,)+(None,)*8)
        prefix.rows=[dict(ready,frame=f) for f in (10,11,12)]
        state=SimpleNamespace(hand_id="a",street="preflop",stacks=(None,)*9,
                              contributions=wagers,seats=(None,)+(True,)*8)
        self.assertEqual(prefix.stack_evidence(state,()),{})
        self.assertEqual(prefix.stack_evidence(state,(),{1:"BTN"})[1]["amount"],1847)
        state.seats=(False,)+(True,)*8
        self.assertEqual(prefix.stack_evidence(state,(),{1:"BTN"}),{})
