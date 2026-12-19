import json
import unittest
import numpy as np
from poker_ai_pro.model54 import estimate
from poker_ai_pro.post_ref53 import cases


class Model54(unittest.TestCase):
    def test_fixed_winner_and_shared_board(self):
        s=dict(board='2h 2c 2d 4d 5d'.split(),pot_bb=8,bets_bb=[2,6],
               effective_bb=10,hero=[['2s','Ah']],villain=[['Kh','Ks']])
        a=estimate(s)
        self.assertAlmostEqual(a['value_bb'],8,delta=.001)
        self.assertLess(a['call_policy'][0][1],.001)
        s.update(board='Th Jh Qh Kh Ah'.split(),hero=[['2c','4s']],villain=[['Kd','Ks']])
        a=estimate(s)
        self.assertAlmostEqual(a['value_bb'],4,delta=.001)
        self.assertTrue(all(p>.999 for p in a['call_policy'][0]))

    def test_card_removal_and_weights(self):
        s=dict(board='2h 2c 2d 4d 5d'.split(),pot_bb=8,bets_bb=[2,6],
               effective_bb=10,hero=[['2s','Ah'],['Qc','Qs']],villain=[['Ah','Kd'],['Jh','Jc']],
               hero_weights=[1,2],villain_weights=[.75,.25])
        a=estimate(s)
        np.testing.assert_allclose(a['hero_prior'],[1/9,8/9])
        self.assertEqual(a['diagnostics'][0]['blocked_mass'],.75)
        self.assertEqual(a['diagnostics'][1]['blocked_mass'],0)
        self.assertAlmostEqual(a['hero_action_ev_bb'][0][0],8)
        with self.assertRaises(ValueError):
            estimate(dict(s,hero_weights=[0,1]))

    def test_policy_bounds_and_isolation(self):
        for s in list(cases())[:3]:
            a=estimate(s)
            self.assertEqual(a,estimate(dict(s,hero_policy='ignored',future_board=['2s'],winner='hero')))
            json.dumps(a,allow_nan=False)
            self.assertLessEqual(a['gap_bb'],.0005)
            self.assertLessEqual(a['lower_bb'],a['value_bb']+1e-10)
            self.assertLessEqual(a['value_bb'],a['upper_bb']+1e-10)
            np.testing.assert_allclose(np.array(a['hero_policy']).sum(axis=1),1)
            self.assertAlmostEqual(np.array(a['hero_action_ev_bb']).max(axis=1)@a['hero_prior'],a['upper_bb'])

    def test_budget_and_sizes(self):
        s=next(cases())
        with self.assertRaises(ArithmeticError):
            estimate(s,limit=1)
        for sizes in ([],[0],[3,3],[4,41]):
            with self.assertRaises(ValueError):
                estimate(dict(s,bets_bb=sizes))
