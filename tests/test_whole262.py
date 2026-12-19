"""No archive, production recordings or application database required."""
from copy import deepcopy
from unittest import TestCase

from poker_ai_pro.offline_review import route262 as route, whole262 as whole


def row(n, folded=()):
    labels=["fold" if s in folded else None for s in range(1,10)]
    return dict(frame=n,street="preflop",pot=36,pot_display_candidate=36,board=[],
                action_labels=labels,contributions=[6,3]+[0]*7,
                stack_candidates=[991,994]+[997]*7)


def folds():
    return [row(i,range(10-i,10)) for i in range(9)]


class Whole262(TestCase):
    def test_unchanged_stream_has_reproducible_route(self):
        rows=folds()
        original=deepcopy(rows)
        opening=route.prepare(rows,3,[3,6])
        self.assertEqual(opening["stacks"],[1000]*9)
        result=route.rebuild(rows,3,opening)
        hands=route.derive(rows,3,result,opening)
        self.assertEqual(len(hands),1)
        self.assertEqual(hands[0]["streets"],["2b3 1b6 9f 8f 7f 6f 5f 4f 3f 2f"])
        self.assertEqual(rows,original)
        self.assertEqual(hands[0]["refund"],3)

    def test_fold_facing_blind_does_not_replace_missing_wager(self):
        rows=folds()
        for r in rows:
            r["action_labels"][7]=None
        opening=route.prepare(rows,3)
        result=route.rebuild(rows,3,opening)
        self.assertEqual(result["actions"][3]["basis"],"unmatched_blind_and_next_action262")
        self.assertEqual(route.derive(rows,3,result,opening)[0]["inferred_actions"],[4])
        rows[5]["contributions"][7]=6
        rows[5]["pot"]=42
        with self.assertRaises(ValueError):
            route.derive(rows,3,route.rebuild(rows,3,opening),opening)

    def test_ambiguous_opening_and_unverified_stack(self):
        rows=folds()
        with self.assertRaises(ValueError):
            route.prepare(rows,4)
        with self.assertRaises(ValueError):
            route.prepare(rows,3,[2,4])
        rows[3]["stack_candidates"][1]=rows[4]["stack_candidates"][1]=9940
        self.assertIsNone(route.prepare(rows,3)["stacks"][1])

    def test_only_a_matching_stack_and_pot_prove_a_short_call(self):
        a,b=row(1),row(2)
        a.update(contributions=[60,0,0,0,0,0,0,0,12],pot=99)
        a["stack_candidates"][8]=4
        b.update(contributions=[60,0,0,0,0,0,0,0,16],pot=103)
        b["stack_candidates"][8]=0
        acts=[]
        route._debits([a,b],acts)
        self.assertEqual([(x["seat"],x["kind"],x["amount"]) for x in acts],[(9,"call",4)])
        b["pot"]=104
        acts=[]
        route._debits([a,b],acts)
        self.assertEqual(acts,[])

    def test_credit_must_be_observed_without_stale_or_unbound_stacks(self):
        rows=folds()
        opening=route.prepare(rows,3)
        candidates=route.derive(rows,3,route.rebuild(rows,3,opening),opening)
        parts=[dict(raw=dict(terminal_frames=[9,10],observations=rows),settlement=None)]
        balances=rows[-1]["stack_candidates"].copy()
        balances[0]+=candidates[0]["payout"]+candidates[0]["refund"]
        receipt=dict(stable_stacks=balances,stack_frames={str(i):[10,11] for i in range(1,10)},
                     tail_frames=[9,10,11])
        def read():
            return whole._receipt(dict(start=0),receipt,parts,candidates,opening,12)
        hand,after,proof=read()
        self.assertEqual(hand["winner"],1)
        self.assertEqual(proof["balances_after_poker"],after)
        receipt["stable_stacks"][0]-=1
        with self.assertRaises(ValueError):
            read()
        receipt["stable_stacks"][0]+=1
        receipt["stack_frames"]["1"]=[11,12]
        with self.assertRaises(ValueError):
            read()

    def test_continuous_clock_and_auxiliary_coverage_are_mandatory(self):
        parts=[dict(raw=dict(end_frame=0,observations=[row(0)])),
               dict(raw=dict(start=2,observations=[row(2)]))]
        times=[100,200,300]
        clocks=(times,[(v,i,1) for i,v in enumerate(times)])
        obs={1:dict(status="ok",capture_ns=200,pot=36,board=[],dealer=3)}
        def inspect():
            return whole._bridge(dict(parts=[dict(dealer=3)]),parts,times,clocks,obs)
        self.assertEqual(inspect()[0]["continuous"],[1,1])
        obs[1]["dealer"]=2
        with self.assertRaises(ValueError):
            inspect()
        obs[1]["dealer"]=3
        clocks[1][2]=(300,4,1)
        with self.assertRaises(ValueError):
            inspect()
        obs.clear()
        clocks[1][2]=(300,2,1)
        with self.assertRaises(ValueError):
            inspect()

    def test_separate_topup_is_not_a_winner_credit(self):
        group=dict(end=2,parts=[dict(dealer=4)])
        next_group=dict(number=2,start=4,parts=[dict(dealer=3)])
        cap=dict(reason="initial",room="abc")
        prior=[dict(raw=dict(capture93=cap,pending_reasons=[]))]
        upcoming=[dict(raw=dict(capture93=cap,observations=[row(4),row(5)]),content_hash="new")]
        info=dict(unit=3,dealt=list(range(1,10)))
        route_proof=dict(actions=[dict(basis="action_text",seat=8,kind="fold")])
        times=list(range(8))
        frames={i:dict(capture_ns=i,status="ok",dealer=4,board=[],banner=True,stack_candidates=[1000]*9)
                for i in (2,3)}
        frames[2]["stack_candidates"][7]=400
        def inspect():
            return whole._boundary(group,prior,info,route_proof,(next_group,upcoming),times,frames,{})
        self.assertEqual(inspect()["between_hands"],{8:600})
        frames[2]["squid_animation"]=True
        self.assertFalse(inspect())
        frames[2]["squid_animation"]=False
        route_proof["actions"].clear()
        self.assertFalse(inspect())
        frames[2]["stack_candidates"][7]=1000
        self.assertEqual(inspect()["between_hands"],{})
        cap["reason"]="room_changed"
        self.assertFalse(inspect())

    def test_recover_collection_only_on_independent_repeat(self):
        first=dict(frame=1,street="flop",pot=60,contributions=[20,10]+[0]*7,stack_candidates=[80,90]+[100]*7)
        end=dict(frame=2,street="flop",contributions=None,pot_display_candidate=70,
                 stack_candidates=[80,80]+[100]*7)
        next_street=dict(frame=3,street="turn",contributions=[0]*9,pot=7,stack_candidates=[80,80]+[100]*7)
        bet=dict(frame=4,street="turn",contributions=[30]+[0]*8,pot=100,stack_candidates=[50,80]+[100]*7)
        rows=[first,end,next_street,bet]
        events=[dict(frame=3,seat=1,street="turn",kind="bet",amount=None)]
        route._collection(rows,events)
        self.assertIsNone(events[0]["amount"])
        route._collection(rows+[dict(bet,frame=5)],events)
        self.assertEqual([(e["street"],e["kind"],e["amount"]) for e in events],
                         [("flop","call",10),("turn","bet",30)])
        self.assertEqual(next_street["pot"],7)

