"""Offline paired EV uses the same trajectories as the original action table."""
from math import sqrt
from statistics import stdev
from unittest import TestCase
from unittest.mock import patch

from poker_ai_pro import multi55
from tests.spots55 import table
from tests.test_general62 import royal


class PairTests(TestCase):
    def test_shared_samples(self):
        record=table(4,'flop')
        options=dict(samples=40,seed=5542)
        original=multi55.run(record,**options)
        with patch.object(multi55,'deal',wraps=multi55.deal) as draws:
            detailed=multi55.run(record,paired=True,**options)
        self.assertEqual(draws.call_count,1)
        pairs=detailed.pop('paired')
        self.assertEqual(original,detailed)
        rows=original['actions']
        self.assertEqual([(p['i'],p['j']) for p in pairs],
                         [(i,j) for i in range(len(rows)) for j in range(i+1,len(rows))])
        for p in pairs:
            a,b=rows[p['i']],rows[p['j']]
            self.assertAlmostEqual(p['delta'],a['combined_ev']-b['combined_ev'])
            self.assertLessEqual(p['se'],a['standard_error']+b['standard_error']+1e-9)

    def test_constant_royal_with_squid(self):
        r=royal(True)
        out=multi55.run(r,samples=8,paired=True)
        a,b=out['actions']
        p,=out['paired']
        self.assertAlmostEqual(p['delta'],a['combined_ev']-b['combined_ev'])
        self.assertNotAlmostEqual(p['delta'],a['chip_ev']-b['chip_ev'])
        self.assertAlmostEqual(p['se'],0)
        r['input_snapshot']['state']['squid_remaining']=None
        chip_only=multi55.run(r,samples=8,paired=True)
        self.assertNotIn('paired',chip_only)
        self.assertTrue(all(a['combined_ev'] is None for a in chip_only['actions']))
        self.assertEqual(chip_only,multi55.run(r,samples=8))

    def test_large_common_noise(self):
        moments=multi55._PairedMoments(3)
        for k in (-1,1,-2,2):
            baseline=10**10*k
            moments.add([baseline+10**9+k,baseline,baseline-1])
        a,b,c=moments.summary()
        self.assertAlmostEqual(a['delta'],10**9)
        self.assertAlmostEqual(b['delta'],10**9+1)
        self.assertAlmostEqual(a['se'],stdev([-1,1,-2,2])/sqrt(4))
        self.assertEqual(c,dict(i=1,j=2,delta=1,se=0))
