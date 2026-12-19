from itertools import product
import unittest
from unittest.mock import patch
import numpy as np

from poker_ai_pro.matrix59 import solve
from poker_ai_pro.pf_refine52 import setup, sample, Cash
from poker_ai_pro.pf_tree52 import play
from tests.pf_spots import spot


def classic(bb=False):
    order = [4,5,6,7,8,9,1,2]
    line = [(s,6 if s in (9,2) else None) for s in order] if bb else []
    r=spot('nine_squid',9,3 if bb else 4,line)
    r['input_snapshot']['state'].update(squid_remaining=6,squid_owners=['absent']*7+['present']*2)
    r['input_snapshot']['replay']['game']='classic-squid'
    return r


class Matrix59(unittest.TestCase):
    def test_profiles_direct(self):
        r=classic(True)
        n=40
        out=solve(r,samples=n)
        self.assertEqual(out['profiles'],4)
        b,p,moves,_,_,d,idx,v=setup(r)
        self.assertEqual(out['voters'],[p[j+1] for j in v])
        hands,ranks=sample(np.random.default_rng(59),tuple(b.state.hero_cards),[x[0] for x in d[1:]],n)
        values=np.column_stack([np.full(n,d[0][1][idx])]+[x[1][hands[:,j]] for j,x in enumerate(d[1:])])
        ref=next(i for i,m in enumerate(moves) if m[0]=='CHECK')
        c=Cash(b,p)
        for column,style in enumerate(product((0,1),repeat=len(v))):
            pay=[]
            for move in moves:
                chips,fish,adj=c.settle(play(b,move,values,np.array(style)),ranks)
                pay.append(chips[:,0]+fish[:,0]+adj)
            delta=np.array(pay)-pay[ref]
            np.testing.assert_allclose(np.array(out['matrix'])[:,column],delta.mean(axis=1),atol=1e-9)
            self.assertTrue(np.all(delta.std(axis=1,ddof=1)/np.sqrt(n)<=np.array(out['errors'])+1e-8))

    def test_count_and_reference(self):
        r=classic()
        a=solve(r,samples=32)
        self.assertEqual(a,solve(r,samples=32))
        self.assertEqual(a['profiles'],256)
        self.assertEqual(a['matrix'][a['moves'].index(['FOLD',0])],[0.]*256)
        with patch('poker_ai_pro.matrix59.batch',return_value=np.zeros((256,15))):
            with self.assertRaises(ArithmeticError):
                solve(r,samples=32)

    def test_unknown(self):
        r=classic()
        for n in (True,0,1,8.0):
            with self.assertRaises(ValueError):
                solve(r,samples=n)
        for k in (None,5):
            r['input_snapshot']['state']['squid_remaining']=k
            with self.assertRaises(ValueError):
                solve(r,samples=16)
