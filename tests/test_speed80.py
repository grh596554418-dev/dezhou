"""Deterministic checks for reuse in the simulation loop, independent of CPU speed."""
from unittest import TestCase
from unittest.mock import patch

from coverage73 import classic, small
from poker_ai_pro import base73, g54_offline_tree as tree, prebase73, response55


class Speed80(TestCase):
    def test_cached_scores_do_not_alias_actions_or_skip_card_validation(self):
        args = ((),("Ad","8d"),"CO",24,24,42,4,0,1,(18,36,2),60,597,False)
        other = ((),("As","8s"),*args[2:])
        expected = response55.probabilities(*args)
        hits = response55._distribution.cache_info().hits
        response55.probabilities(*other).clear()
        self.assertGreater(response55._distribution.cache_info().hits,hits)
        self.assertEqual(response55.probabilities(*args),expected)
        self.assertNotEqual(response55.probabilities(*args[:-1],True),expected)
        for cards in (("Ad","Ad"),(["Ad"],"8d")):
            with self.assertRaises(ValueError):
                response55.probabilities((),cards,*args[2:])
        opts = dict(position="CO",bb=6,high=6,committed=0,stack=600,pot=36,
                    active=9,raises=0,callers=0,minimum=12,maximum=600)
        prebase73.plan(args[1],**opts)["targets"].clear()
        self.assertTrue(prebase73.plan(args[1],**opts)["targets"])

    def test_pending_ring_wraps_after_reopen_without_reviving_folded_seat(self):
        order = [9,7,3,6,1]
        live = {7,3,6,1}
        initial = dict(order=order,active=live,pending=live.copy(),
                       remaining=dict.fromkeys(order,100),committed=dict.fromkeys(order,0),
                       acted={},high=0,last_full=6,raises=0,callers=0,facing=None)
        seen=[]
        def choose(seat,due,call,minimum,*args,context,active_seats):
            pending,funded,*_ = context
            self.assertLessEqual(pending,funded)
            seen.append((seat,due,len(pending)))
            if seat==3:
                return "FOLD",0
            if seat==1:
                return "RAISE",minimum
            return "CALL",call
        active,paid,actions,_,refund = tree.betting_round(
            initial,dict.fromkeys(order,0),("BET",6),choose,contextual=True,include_active=True)
        self.assertEqual(seen,[(3,6,3),(6,6,2),(1,6,1),(7,6,2),(6,6,1)])
        self.assertEqual(active,{7,6,1})
        self.assertEqual([s for s,*_ in actions],[7,3,6,1,7,6])
        self.assertEqual((sum(paid.values()),refund),(36,0))
        self.assertEqual(initial["pending"],live)
        self.assertEqual(initial["order"],[9,7,3,6,1])

    def test_reuse_matches_uncached_all_streets_and_both_blinds(self):
        def uncached(maxsize):
            return lambda f:f
        for record in (classic("preflop"),classic("flop",5),
                       small(classic("turn",3)),classic("river",2)):
            def run():
                return base73.run(record,refine=False,seed=80,samples=31)
            with (patch.object(tree,"lru_cache",uncached),
                  patch.object(response55,"_distribution",response55._distribution.__wrapped__),
                  patch.object(prebase73,"_sizes",prebase73._sizes.__wrapped__),
                  patch.object(tree,"layer_pots",wraps=tree.layer_pots) as full):
                expected = run()
            with patch.object(tree,"layer_pots",wraps=tree.layer_pots) as cached:
                actual = run()
            self.assertLess(cached.call_count,full.call_count)
            self.assertEqual(actual,expected)
            self.assertEqual(actual,run())
