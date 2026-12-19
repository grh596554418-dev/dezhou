from copy import deepcopy
from itertools import permutations
from math import fsum
from unittest import TestCase

from coverage73 import classic
from poker_ai_pro.base73 import run
from poker_ai_pro.g54.poker_math.squid_round import SEATS, SquidRound
from poker_ai_pro.offline_review.squid_ui79 import build
from poker_ai_pro.squid108 import bounds, continuation, simulate
from tests.test_squid79 import closed


class FinalPair(TestCase):
    def test_equal_rates_all_stages(self):
        for bb in (4,6):
            for n in range(2,10):
                state=SquidRound(frozenset(range(n+1,10)),bb)
                result=continuation(state,{None:.4,1:.4,2:.2},[1]*9)
                for seat in SEATS:
                    p=.4/n+(.6-{1:.4,2:.2}.get(seat,0.))/(n-1) if seat<=n else 0.
                    self.assertAlmostEqual(result["payer"][seat-1],p)
                    self.assertAlmostEqual(result["transfer"][seat-1],6*bb*(1-9*p))
                self.assertAlmostEqual(fsum(result["loss"]),48*bb)
                self.assertAlmostEqual(fsum(result["receipt"]),48*bb)

    def test_nonuniform_direct_enumeration_and_full_play(self):
        state=SquidRound(frozenset({2,4,5,7,9}))
        awards={None:.35,1:.45,6:.2}
        rates=[.3,2.,4.,1.,.7,1.,2.,.5,9.]
        expected=[0.]*9
        for winner,probability in awards.items():
            for order in permutations(SEATS-state.holders-{winner}):
                mass=probability
                for i,seat in enumerate(order[:-1]):
                    mass*=rates[seat-1]/sum(rates[s-1] for s in order[i:])
                expected[order[-1]-1]+=mass
        report=simulate(state,awards,rates,rounds=10000)
        for i,p in enumerate(expected):
            self.assertAlmostEqual(report["expected"]["payer"][i],p,places=13)
            self.assertLessEqual(abs(report["payer"][i]-p),5*report["payer_se"][i]+1e-10)
        self.assertAlmostEqual(fsum(report["transfer"]),0.)

    def test_terminal_loss_and_invalid_inputs(self):
        state=SquidRound(frozenset(range(3,10)))
        report=simulate(state,{1:1},[1]*9,rounds=1)
        self.assertEqual(report["transfer"],[36,-288]+[36]*7)
        for awards,rates in [({3:1},[1]*9),({None:1},[0]*9),({1:.3},[1]*9)]:
            with self.assertRaises(ValueError):
                continuation(state,awards,rates)
        with self.assertRaises(ValueError):
            simulate(state,{1:1},[1]*9,rounds=0)

    def test_compare_under_same_rates_only(self):
        # Identical award distributions. The independent ranges overlap,
        # but at each fixed rate the second action always wins by 5.
        state=SquidRound(frozenset(range(3,10)))
        ref={"award":[0.]*9}
        info={"award":[1.]+[0.]*8}
        rows=[dict(chip_ev=c,total_ev=c+162) for c in (0,5)]
        report=bounds(state,1,rows,ref,[info,info])
        self.assertEqual(report["stable_leaders"],[1])
        self.assertEqual(report["rows"][0],dict(total_range=[0.,324.],max_regret=5.))
        self.assertEqual(report["rows"][1]["max_regret"],0.)

    def test_mixed_current_outcomes_against_all_full_orders(self):
        state=SquidRound(frozenset({5,6,7,8,9}),4)
        ref={"award":[.3,.1,.2,0.]+[0.]*5}
        points=[ref,{"award":[0.,.2,.6,.1]+[0.]*5},{"award":[.35,.3,.1,.25]+[0.]*5}]
        def net(order,point):
            # Explicitly remove each possible current winner, then settle.
            result=0.
            for s,p in [(None,1.-sum(point["award"])),*enumerate(point["award"],1)]:
                payer=[k for k in order if k!=s][-1]
                result+=p*(-192 if payer==1 else 24)
            return result
        chips=[0.,6.,-7.]
        outcomes=[[c+net(order,p)-net(order,ref) for c,p in zip(chips,points)]
                  for order in permutations((1,2,3,4))]
        rows=[dict(chip_ev=c,total_ev=fsum(x[i] for x in outcomes)/24) for i,c in enumerate(chips)]
        report=bounds(state,1,rows,ref,points)
        for i,r in enumerate(report["rows"]):
            self.assertAlmostEqual(r["max_regret"],max(max(x)-x[i] for x in outcomes))
            self.assertAlmostEqual(r["total_range"][0],min(x[i] for x in outcomes))
            self.assertAlmostEqual(r["total_range"][1],max(x[i] for x in outcomes))

    def test_actual_sample_and_closed_solver_with_ui(self):
        for record in (classic("turn",3),closed(False)):
            q=run(record,refine=False,samples=24) if record["input_snapshot"]["state"]["street"]!="river" else run(record)
            row=q["actions"][0]
            detail=q["baseline"]["squid79"]
            self.assertFalse(detail["bounds108"]["used_for_policy"])
            self.assertIn("首选总 EV 范围",build(q,row)["detail"])
            bad=deepcopy(q)
            bad["baseline"]["squid79"]["bounds108"]["rows"][0]["max_regret"]+=1
            self.assertFalse(build(bad,row)["valid"])
