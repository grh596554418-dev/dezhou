from unittest import TestCase

from poker_ai_pro import base73, engine121
from poker_ai_pro.hand112 import play
from poker_ai_pro.ranges128 import integral_reweight
from poker_ai_pro.table111 import deal


class IntegralWeights(TestCase):
    def test_flat_identity_support_and_precision(self):
        original = {0:0,1:1,2:10**20,3:10**20}
        self.assertEqual(integral_reweight(original,1.),original)
        for factor in (.8,1.25):
            counts = integral_reweight(original,factor)
            self.assertEqual(list(counts),list(original))
            self.assertEqual(counts,{0:0,1:1,2:2**40,3:2**40})
            full = integral_reweight(dict.fromkeys(range(1326),7),factor)
            self.assertLess(sum(full.values()),2**53)
        for invalid in ({}, {1:False}, {1:0}, {1:-1,2:3}):
            with self.assertRaises(ValueError):
                integral_reweight(invalid,.8)

    def test_two_opponents_with_observed_limp_and_grouped_sampling(self):
        views = []
        def passive(v):
            if v.seat not in (1,8,9):
                return "FOLD",0
            if v.street=="flop" and not views:
                views.append(v)
            return ("CALL" if v.due else "CHECK"),v.call
        play(deal(1340000),passive)
        v, = views
        self.assertEqual(len(v.active),3)
        for power,n in ((.8,8),(1.25,400)):
            q = base73.run(engine121.snapshot(v),refine=False,samples=n,
                           simulation127={"range_power":power})
            self.assertEqual(q["baseline"]["level"],"B")
            self.assertEqual(len(q["ranges"]),2)
            for row in q["ranges"].values():
                self.assertAlmostEqual(sum(row["joint104"]["after_mass"]),1.)
            log = []
            engine121.policy(samples=n,experiment={"range_power":power},log=log)(v)
            self.assertEqual(log[0]["verification"],"verified")
