import unittest
import numpy as np
from solve import payouts,deal,menu,ROOT,json,build

class Study(unittest.TestCase):
    def test_side_and_refund(self):
        ranks=np.array([[9,8,7,0,0,0,0,0,0]])
        net,fish=payouts(np.array([20,40,90]+[0]*6),np.array([True]*3+[False]*6),ranks,np.zeros(9,bool))
        np.testing.assert_allclose(net[0],np.array([87*.97-23,40*.97-43,-43]+[-3]*6))
        self.assertAlmostEqual(fish[0,0],36)
        np.testing.assert_allclose(fish[0,1:],-4.5)
    def test_split(self):
        net,fish=payouts(np.array([20,40,50]+[0]*6),np.array([True]*3+[False]*6),
                        np.array([[9,9,2,0,0,0,0,0,0]]),np.zeros(9,bool))
        self.assertEqual(abs(fish).sum(),0)
        self.assertAlmostEqual(net[0,0],87*.97/2-23)
    def test_end(self):
        holders=np.array([False,False]+[True]*7)
        rank=np.array([[2,1]+[0]*7])
        chips,change=payouts(np.array([900,900]+[0]*7),np.array([True,True]+[False]*7),rank,holders)
        self.assertAlmostEqual(chips.sum(),-18)
        np.testing.assert_allclose(change[0]+36-324*(~holders)/2,[36,-288]+[36]*7)
    def test_fold(self):
        net,fish=payouts(np.array([9,6]+[0]*7),np.array([True]+[False]*8),
                        np.array([[1,2]+[0]*7]),np.array([True]+[False]*8))
        self.assertAlmostEqual(net[0,0],30)
        self.assertEqual(abs(fish).sum(),0)
    def test_inputs(self):
        inputs=json.loads((ROOT/'poker_ai_pro_reports/requests49.json').read_bytes())
        self.assertEqual(len(inputs['requests']),78)
        for row in inputs['requests']:
            d=row['decision']
            for kind,t in menu(d):
                if kind=='fold':continue
                name='ALL_IN' if kind=='jam' else kind.upper()
                a=next(x for x in d['legal'] if x['action_id']==name)
                self.assertTrue(a['min_amount']<=t<=a['max_amount'])
    def test_reproducible(self):
        a,b=deal(32,93)
        c,d=deal(32,93)
        np.testing.assert_equal(a,c)
        np.testing.assert_equal(b,d)
