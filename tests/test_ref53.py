import unittest
from collections import Counter
from itertools import combinations
import numpy as np
from poker_ai_pro.post_ref53 import cases,coefficients,library,solve
from poker_ai_pro.g54.poker_math.cards import DECK,reference_rank


class Reference53(unittest.TestCase):
    def test_library(self):
        spots=library()
        self.assertEqual(Counter(s['street'] for s in spots),dict(flop=3,turn=3,river=3))
        for spec,s in zip(cases(),spots,strict=True):
            self.assertEqual(spec,{k:s[k] for k in spec})
            base,d=coefficients(spec)
            x,y=np.array(s['hero_policy']),np.array(s['call_policy'])
            self.assertTrue((x>=0).all() and (y>=0).all() and (y<=1).all())
            np.testing.assert_allclose(x.sum(axis=1),1)
            u=base.copy()
            for j in range(len(y)):
                u[:,1:]+=d[:,1:,j]*y[j]
            np.testing.assert_allclose(u/np.array(s['hero_prior'])[:,None],s['hero_action_ev_bb'],atol=1e-10)
            hi=u.max(axis=1).sum()
            lo=(base*x).sum()+np.minimum((x[:,:,None]*d).sum(axis=0),0).sum()
            self.assertLessEqual(hi-lo,.001)
            self.assertAlmostEqual(hi-lo,s['gap_bb'])
            self.assertAlmostEqual((u*x).sum(),s['value_bb'])
            self.assertLessEqual(lo-1e-10,s['value_bb'])
            self.assertLessEqual(s['value_bb'],hi+1e-10)

    def test_showdown_independent(self):
        for s in list(cases())[:3]:
            h,v=['Kh','Ks'],['Ac','Qs']
            s.update(hero=[h],villain=[v])
            base,delta=coefficients(s)
            free=set(DECK)-set(h+v+s['board'])
            values=[]
            for run in combinations(free,5-len(s['board'])):
                board=s['board']+list(run)
                a,b=reference_rank(board+h),reference_rank(board+v)
                values.append((a>b)+.5*(a==b))
            equity=sum(values)/len(values)
            self.assertAlmostEqual(base[0,0],12*equity)
            for i,b in enumerate(s['bets_bb'],1):
                self.assertAlmostEqual(base[0,i]+delta[0,i,0],(12+2*b)*equity-b)

    def test_card_removal(self):
        s=list(cases())[2]
        s.update(hero=[['Kh','Ks'],['5h','4h']],villain=[['Kh','Ts'],['Ac','Qs']])
        base,d=coefficients(s)
        self.assertEqual(base[:,1].tolist(),[4,8])
        self.assertTrue((d[0,:,0]==0).all())
        s['villain'].pop()
        with self.assertRaises(ValueError):
            solve(s)
        s.update(hero=[['Kh','Kh']])
        with self.assertRaises(ValueError):
            solve(s)

    def test_trivial(self):
        s=list(cases())[2]
        s.update(hero=[['Ac','Ad']],villain=[['7c','7s']])
        result=solve(s)
        self.assertAlmostEqual(result['value_bb'],12,delta=.001)
