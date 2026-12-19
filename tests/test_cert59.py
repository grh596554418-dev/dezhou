from unittest import TestCase,skipUnless
from importlib.util import find_spec
from poker_ai_pro.cert59 import verify,certify


class Matrix59(TestCase):
    @skipUnless(find_spec('scipy'), 'LP build dependency')
    def test_robust(self):
        for matrix,value in [([[2,-2,4],[-2,2,4]],0.),([[-7]*4]*2,-7.),([[3],[3],[1]],3.),([[1,2,1]],1.)]:
            cert=certify(matrix)
            self.assertTrue(verify(matrix,cert))
            self.assertAlmostEqual(cert['lower'],value)
            self.assertAlmostEqual(cert['upper'],value)

    def test_invalid(self):
        cert=dict(primal=[.5,.5],dual=[.5,.5],lower=0.,upper=0.,gap=0.)
        for matrix in [[],[[],[]],None,[[0],[1,2]],[[1,0],[0,-1]],[[True,0],[0,-1]],[[float('inf'),2]]]:
            self.assertRaises(ValueError,verify,matrix,cert)
        m=[[1,-1],[-1,1]]
        self.assertTrue(verify(m,cert))
        for change in [dict(gap=-1),dict(primal=[0,1]),dict(dual=[.4,.6]),dict(lower=float('nan')),
                       dict(upper=.1),dict(dual=[.1]),dict(primal=[1,1]),dict(primal=[-1,2])]:
            self.assertRaises(ValueError,verify,m,dict(cert,**change))
