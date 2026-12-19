from unittest import TestCase
from random import Random
from poker_ai_pro.solve73 import solve
from poker_ai_pro.cert59 import verify


class Matrix(TestCase):
    def check(self,a):
        s=solve(a)
        self.assertFalse(s['formal'])
        self.assertTrue(verify(a,dict(s,primal=s['policy'])))
        p,q=s['policy'],s['dual']
        self.assertAlmostEqual(min(sum(x*y for x,y in zip(p,c)) for c in zip(*a)),s['value'],places=6)
        self.assertAlmostEqual(max(sum(x*y for x,y in zip(q,r)) for r in a),s['value'],places=6)
        return s

    def test_nonuniform(self):
        d=self.check([[2,-1],[-2,4]])
        self.assertAlmostEqual(d['policy'][0],2/3)
        self.assertAlmostEqual(d['dual'][0],5/9)
        self.assertAlmostEqual(d['value'],2/3)

    def test_mixed_and_translated(self):
        x=[[0,1,-1],[-1,0,1],[1,-1,0]]
        for shift in (-6000,0,6000):
            d=self.check([[c+shift for c in r] for r in x])
            for p in d['policy']:self.assertAlmostEqual(p,1/3)

    def test_degenerate(self):
        for a,v in [([[0.,0.],[0.,0.]],0),([[-5],[-1]],-1),([[4,3]],3),
                    ([[2,2],[-1,0],[2,2]],2),([[9.]],9)]:
            self.assertAlmostEqual(self.check(a)['value'],v)

    def test_random(self):
        rng=Random(73)
        for width in (2,3,8,32,256):
            for size in (2,5,9):
                self.check([[rng.randint(-3000,10000) for _ in range(width)] for _ in range(size)])

    def test_malformed(self):
        for a in [[],[[]],[[1],[2,3]],[[True]],[[float('nan')]],[[float('inf')]],None]:
            with self.assertRaises(ValueError):solve(a)
