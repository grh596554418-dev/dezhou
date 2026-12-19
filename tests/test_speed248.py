"""Exact price and response parity. Wall-clock checks run separately on replay."""
from itertools import combinations
from math import nextafter
from unittest import TestCase

from poker_ai_pro import prebase73, match105, response55
from poker_ai_pro.history.raise_responses import shrunk_response


class Speed248(TestCase):
    def test_all_opponent_subsets_and_commitments(self):
        capacity={1:5,2:150,3:40,4:40,5:150,6:0}
        indexed=prebase73.matching_limits248(capacity)
        commits={s:min(capacity[s],s*3) for s in capacity}
        stacks={s:capacity[s]-commits[s] for s in capacity}
        for count in range(2,7):
            for group in combinations(capacity,count):
                live=set(group)
                for seat in live:
                    expected=prebase73.matched_stack(seat,live,capacity,commits[seat])
                    self.assertEqual(indexed(seat,live,commits[seat]),expected)
                    cap=max(capacity[s] for s in live if s!=seat)-commits[seat]
                    if cap<0:
                        with self.assertRaises(ArithmeticError):
                            match105.depth(seat,live,commits,stacks,0,12)
                    else:
                        actual,option=match105.depth(seat,live,commits,stacks,0,12)
                        self.assertEqual(actual,expected)
                        self.assertEqual(option,None if not expected else 12 if expected==stacks[seat]
                                         else min(12,expected+commits[seat]))

    def test_unopened_street_exact_rng_boundaries(self):
        board=("8c","5s","Ah","9h","2s")
        for k in (3,4,5):
            for hand in (("As","Ac"),("Ah","3d"),("6h","7h"),("Kd","2d")):
                for stack in (6,19,60,500):
                    for total in (9,21,48,261):
                        args=(board[:k],hand,"BTN",0,0,6,5,0,0,None,total,stack,True)
                        if "Ah" in hand:
                            with self.assertRaises(ValueError):
                                response55.choose(*args,.5)
                            continue
                        dist=response55.probabilities(*args)
                        bet=next(iter(dist))
                        p=dist[bet]
                        for roll in (0.,nextafter(p,0.),p,nextafter(p,1.),.99999):
                            self.assertEqual(response55.choose(*args,roll),
                                             bet if roll<p else ("CHECK",0))

    def test_mixing_preserves_each_binary_float_and_iterables(self):
        prior=(.33,.42,.25)
        for weight in (0.,.05,.47,1.):
            mix=(weight,.3*weight,.5*weight,.2*weight)
            expected=tuple((1-weight)*p+v for p,v in zip(prior,mix[1:]))
            self.assertEqual(shrunk_response(prior,mix),expected)
            self.assertEqual(shrunk_response(iter(prior),iter(mix)),expected)
