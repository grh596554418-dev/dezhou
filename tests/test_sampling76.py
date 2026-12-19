"""Distribution and uncertainty checks for the training-only sampler."""
from collections import Counter
from itertools import combinations, count, islice
from math import sqrt
from random import Random
from statistics import stdev
from unittest import TestCase
from unittest.mock import patch

from poker_ai_pro.base73 import run
from poker_ai_pro.sampling76 import GROUP, Grouped, column, deal, deep_prices, trajectories
from tests.spots55 import table


class Sampling(TestCase):
    def test_deep_pressure_only_on_contestable_increase(self):
        pending = dict(high=309,committed={1:0,2:309,3:0,4:0},
                       remaining={1:2213,2:937,3:331,4:3000})
        plans = [("FOLD",0),("CALL",309),("RAISE",618),("RAISE",1246),("ALL_IN",2213)]
        # Folded seat 4 has a higher stack and no right to overcall.
        bets = {1:72,2:381,3:72,4:0}
        rows = deep_prices(plans,1,[2,3],pending,bets,12,6)
        self.assertEqual([r["effective_increase"] for r in rows],[0,0,309,937,937])
        self.assertEqual(rows[-1],rows[-2])
        self.assertEqual(rows[-1],dict(effective_increase=937,pot=537,bb=6))
        pending["remaining"][1] = 100
        short, = deep_prices([("ALL_IN",100)],1,[2,3],pending,bets,12,6)
        self.assertEqual(short,dict(effective_increase=0,pot=328,bb=6))

    def test_full_strata_every_coordinate_distinct_seed_and_groups(self):
        deck = tuple("abcdefg")
        combos = tuple(combinations(deck,2))
        bits = tuple((1<<deck.index(i)) | (1<<deck.index(j)) for i,j in combos)
        seats = [(1,tuple(range(1,len(combos)+1)),len(combos))]
        def sample(seed):
            gen = trajectories(seed,seats,combos,bits,(),deck,3,Counter())
            return list(islice(gen,2*GROUP))
        first = sample(37)
        self.assertEqual(first,sample(37))
        self.assertNotEqual(first,sample(38))
        self.assertNotEqual(first[:GROUP],first[GROUP:])
        for holes,board,rolls,streets in first:
            self.assertEqual(len(set(holes[1]+board)),7)
            self.assertEqual(len(rolls),8)
            self.assertEqual(set(streets),{3,4,5})
        for key in (None,3,4,5):
            for j in (0,1):
                strata = [int((later[key] if key else rolls)[j]*GROUP)
                          for _,_,rolls,later in first[:GROUP]]
                self.assertEqual(sorted(strata),list(range(GROUP)))

    def test_joint_product_conditioned_on_collision_and_retry_budget(self):
        # P(AB,CD) : P(CD,AB) = (4*3) : (1*1). Sampling seat 2 from
        # its remaining combos without rejecting seat 1 would give 4:1.
        seats = [(1,(4,5),5),(2,(1,4),4)]
        rng = Random(148)
        events = Counter()
        for _ in range(500):
            for row in zip(column(rng),column(rng)):
                hands,_ = deal(rng,row,seats,("AB","CD"),(3,12))
                self.assertNotEqual(hands[1],hands[2])
                events[hands[1]] += 1
        self.assertAlmostEqual(events["AB"]/sum(events.values()),12/13,delta=.012)
        with self.assertRaisesRegex(ValueError,"sampling budget"):
            deal(rng,(.5,.5),seats,("AB","AC"),(3,5))

    def test_paired_and_marginal_se_from_independent_group_means(self):
        options = [("CHECK",0),("BET",42)]
        g = Grouped(options)
        # Perfect correlation inside each synthetic group should not
        # divide the observed SE by an extra sqrt(group_size).
        for i in range(20):
            for _ in range(GROUP):
                g.add([0.,i])
        sums = {options[0]:(0,0),options[1]:(190*GROUP,0)}
        estimate = g.inspect(sums,.1)
        fixed = g.inspect(sums,0.,fixed=True)
        self.assertEqual((estimate["groups"],estimate["group_size"]),(20,20))
        self.assertEqual((estimate["leader"],estimate["overlap"]),
                         (fixed["leader"],fixed["overlap"]))
        se = stdev(range(20))/sqrt(20)
        self.assertAlmostEqual(estimate["pairs"][0]["se"],se)
        self.assertAlmostEqual(fixed["pairs"][0]["se"],se)
        self.assertAlmostEqual(g.margin(1)/se,2.093,places=3)

    def test_same_trajectory_prefix_replays_and_seed_changes(self):
        r = table(2,"river")
        def adaptive(tick):
            with patch("poker_ai_pro.g54_offline_tree.perf_counter",side_effect=count(0,tick)):
                return run(r,seed=77)
        a,b = adaptive(0.),adaptive(12.)
        n = a["samples"]
        self.assertEqual(n,b["samples"])
        self.assertEqual(a["baseline"],b["baseline"])
        self.assertEqual(a["actions"],b["actions"])
        self.assertEqual(a["baseline"]["sampling"]["first_accepted"],n)
        self.assertNotEqual(a["paired71"]["reason"],"time_budget")
        fixed = run(r,refine=False,samples=n,seed=77,sampling_risk=True)
        self.assertEqual(fixed["actions"],a["actions"])
        self.assertEqual(fixed["baseline"]["payoff"],a["baseline"]["payoff"])
        other = run(r,refine=False,samples=n,seed=78)
        self.assertNotEqual(other["actions"],fixed["actions"])
        self.assertNotIn("paired71",other)
        for size in (1,19,401):
            small = run(r,refine=False,samples=size)
            self.assertEqual(small["samples"],size)
            self.assertNotIn("sampling",small["baseline"])
