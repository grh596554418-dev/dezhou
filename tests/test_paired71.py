from math import sqrt
from statistics import stdev,NormalDist
from unittest import TestCase
from unittest.mock import patch

from poker_ai_pro.paired71 import Paired
from poker_ai_pro.g54_offline_tree import evaluate
from tests.spots55 import table


class PairedMC(TestCase):
    def test_differences_remove_shared_shock(self):
        keys=[("BET",6),("BET",12),("CHECK",0)]
        p=Paired(keys)
        rows=[(10000*(-1)**i+i%3+3,10000*(-1)**i,10000*(-1)**i-i%5) for i in range(400)]
        for row in rows:p.add(row)
        totals={k:(sum(r[j] for r in rows),0) for j,k in enumerate(keys)}
        report=p.inspect(totals,.1)
        self.assertEqual(report["reason"],"separated")
        self.assertAlmostEqual(report["critical"],NormalDist().inv_cdf(1-.05/18))
        self.assertEqual(len(report["pairs"]),3)
        for pair in report["pairs"]:
            d=[r[pair["i"]]-r[pair["j"]] for r in rows]
            self.assertAlmostEqual(pair["se"],stdev(d)/sqrt(400))
            self.assertAlmostEqual(pair["delta"],sum(d)/400)

    def test_scheduled_limits(self):
        keys=[("FOLD",0),("CHECK",0)]
        totals=dict.fromkeys(keys,(0,0))
        p=Paired(keys)
        for n in range(1,4):
            for _ in range(400):p.add([0,0])
            result=p.inspect(totals,n*.1)
            self.assertEqual(result["reason"],"sample_cap" if n==3 else "continue")
            self.assertTrue(result["overlap"])
            self.assertEqual(result["leader"],1)

    def test_slow_pilot_identical_to_fixed(self):
        r=table(4,'flop')
        fixed=evaluate(r,samples=400)
        self.assertNotIn("paired71",fixed)
        with patch('poker_ai_pro.g54_offline_tree.perf_counter',side_effect=[0.,.05,.95]):
            result=evaluate(r,refine=True)
        self.assertEqual(result['samples'],400)
        self.assertEqual(result['actions'],fixed['actions'])
        self.assertIn(result['paired71']['reason'],('time_budget','separated'))

    def test_no_total_no_extra_rollouts(self):
        r=table(9,'flop')
        r['input_snapshot']['replay']['game']='classic-squid'
        result=evaluate(r,refine=True)
        self.assertEqual(result['paired71']['reason'],'missing_total')
        self.assertIsNone(result['paired71']['overlap'])
        self.assertEqual(result['samples'],400)

    def test_prefix_reproduces_extended_draws(self):
        r=table(4,'flop')
        with patch('poker_ai_pro.g54_offline_tree.perf_counter',return_value=0):
            result=evaluate(r,samples=400,refine=True)
        n=result["samples"]
        self.assertIn(n,[800,1200])
        self.assertEqual(result["paired71"]["samples"],n)
        fixed=evaluate(r,samples=n)
        self.assertEqual(result["actions"],fixed["actions"])
        self.assertEqual(result["all_in_branches"],fixed["all_in_branches"])
        self.assertEqual(sum(b["count"] for b in result["all_in_branches"].values()),n)
