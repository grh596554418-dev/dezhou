from unittest import TestCase
from poker_ai_pro.retrieval58 import retrieve
from poker_ai_pro.precision63 import _target
from tests.test_general62 import royal


class Precision63Tests(TestCase):
    def test_independent_confirmation_only(self):
        for squid in (False, True):
            r = royal(squid)
            result = retrieve(r, generalize=True, samples=10, seed=75, max_samples=500)
            meta = result.pop('precision')
            self.assertEqual(meta['planned_draws'],820)
            self.assertFalse(meta['at_cap'])
            self.assertEqual(meta['pilot']['status'],'unstable')
            self.assertEqual(meta['confirmation']['status'],'stable')
            self.assertEqual(len({meta[k][s] for k in ('pilot','confirmation')
                                  for s in ('seed','validation_seed')}),4)
            direct = retrieve(r,generalize=True,samples=400,seed=meta['confirmation']['seed'])
            self.assertEqual(result,direct)

    def test_no_retry(self):
        r = royal(False)
        for n,cap in [(400,500),(20,20),(20,200)]:
            result = retrieve(r,generalize=True,samples=n,max_samples=cap)
            meta = result.pop('precision')
            self.assertIsNone(meta['confirmation'])
            self.assertEqual(meta['at_cap'],n==cap)
            self.assertEqual(result,retrieve(r,generalize=True,samples=n))
        r['input_snapshot']['replay']['rake_cap']=55
        self.assertNotIn('precision',retrieve(r,generalize=True,samples=4,max_samples=500))

    def test_planning_and_bounds(self):
        for cap in (-1,True,3,500001):
            with self.assertRaises(ValueError):
                retrieve({},samples=8,max_samples=cap,generalize=True)
        with self.assertRaises(ValueError):
            retrieve({},samples=8,max_samples=500)
        g = dict(samples=1000,weighted_error=2.4,holdout_loss=0)
        self.assertEqual(_target(g,6500),4000)
        self.assertEqual(_target(g,2000),2000)
        self.assertEqual(_target(dict(g,holdout_loss=2),6500),6500)
        a = dict(action='CALL',target=3,ev=5,se=1,low=2,high=8)
        b = dict(a,action='FOLD',target=0,ev=4,low=3,high=5)
        self.assertEqual(_target(dict(samples=1000,intervals=[[a,b],[a,b]]),6000),6000)
