import unittest
import json
import numpy as np
from poker_ai_pro.g54.p1_engine import bind_input
from poker_ai_pro.g54.state import TableState
from poker_ai_pro.post_range53 import ranges,_features,_compare
from poker_ai_pro.pf_ranges import COMBOS
from tests.post_spots53 import post


def bind(r):
    d=r['input_snapshot']
    return bind_input(TableState(**{k:tuple(v) if isinstance(v,list) else v
                                    for k,v in d['state'].items()}),d['replay'])


class Range53(unittest.TestCase):
    def test_card_removal_and_pairwise(self):
        for n in range(2,10):
            b=bind(post('flop',n,True,True))
            w,report=ranges(b)
            json.dumps(report,allow_nan=False)
            self.assertEqual(len(w),n)
            self.assertEqual(len(report['comparisons']),n-1)
            valid=[not set(c).intersection(b.state.visible_cards) for c in COMBOS]
            for weights in w.values():
                np.testing.assert_array_equal(valid,weights>0)
            for info in report['comparisons'].values():
                self.assertAlmostEqual(info['hero_equity']+info['opponent_equity'],1)
                self.assertTrue(0<=info['hero_nuts']<=1)

    def test_street_local_evidence(self):
        r=post('river',2,True,True)
        a=ranges(bind(r))[1]
        r['input_snapshot']['state']['visible_cards'][-1]='Th'
        for row in r['input_snapshot']['replay']['panel_route']:
            row['pot_before']=99999
        b=ranges(bind(r))[1]
        self.assertEqual(a['seats'][2]['actions'][:2],b['seats'][2]['actions'][:2])
        self.assertEqual(b['seats'][2]['actions'][-1]['pot_before'],42)
        self.assertNotEqual(a['comparisons'],b['comparisons'])
        r['input_snapshot']['state']['hero_cards']=['2c','Kd']
        self.assertEqual(b,ranges(bind(r))[1])

    def test_prefix_effect(self):
        a,b=[ranges(bind(post('turn',2,raised,True)))[1] for raised in (True,False)]
        self.assertGreater(abs(a['comparisons'][2]['hero_equity']-
                               b['comparisons'][2]['hero_equity']),.01)

    def test_absolute_nuts_board_and_collisions(self):
        board=('As','Ks','Qs','Js','Ts')
        valid=_features(board)[0]
        info=_compare(board,valid.astype(float),valid.astype(float))
        self.assertAlmostEqual(info['hero_equity'],.5)
        self.assertEqual(info['hero_nuts'],1)
        self.assertEqual(info['opponent_nuts'],1)
        self.assertEqual(info['mc_se'],0)
        one=np.zeros(1326)
        one[0]=1
        with self.assertRaises(ValueError):
            _compare(board,one,one)
