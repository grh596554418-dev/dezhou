import json
import unittest
from unittest.mock import patch

from poker_ai_pro.g54_offline_tree import evaluate
from poker_ai_pro.multi55 import run, refine
from tests.spots55 import spots, table

WEIGHTS = [1,1,2,1,1,1,1,1,1]


class Bridge57(unittest.TestCase):
    def setUp(self):
        self.record = dict(spots())['classic_squid']

    def check_accounting(self, result, key='squid_delta'):
        json.dumps(result, allow_nan=False)
        self.assertEqual(result['squid']['current']['payer'][3], 1/3)
        for row in result['actions']:
            fish = row['squid']
            self.assertAlmostEqual(sum(fish['award'].values()) + fish['no_award'], 1)
            self.assertAlmostEqual(sum(fish['transfer'].values()), 0)
            self.assertAlmostEqual(sum(fish['payer'].values()), 1)
            self.assertAlmostEqual(fish['payer'][3],fish['award'][4]+fish['no_award']/3)
            self.assertAlmostEqual(fish['transfer'][3]-fish['reference_transfer'], row[key])
            if key=='squid_delta':
                self.assertAlmostEqual(row['chip_ev']+row[key],row['combined_ev'])

    def test_reference_and_current_hand(self):
        result = run(self.record, samples=96, squid_weights=WEIGHTS)
        self.check_accounting(result)
        equal = run(self.record, samples=96)
        self.assertEqual(result['actions'][0]['squid_delta'], 0.)
        for a,b in zip(result['actions'],equal['actions']):
            self.assertEqual(a['chip_ev'], b['chip_ev'])
            self.assertEqual(a['squid']['award'], b['squid']['award'])
        self.assertTrue(any(a['squid_delta']!=b['squid_delta']
                            for a,b in zip(result['actions'],equal['actions'])))

    def test_legacy_and_unavailable(self):
        result = evaluate(self.record, samples=16, squid_weights=WEIGHTS)
        self.check_accounting(result, 'squid_ev')
        with self.assertRaises(ValueError):
            evaluate(self.record,preflop_baseline=True,squid_weights=WEIGHTS)
        self.record['input_snapshot']['state']['squid_remaining']=2
        result=run(self.record,samples=8,squid_weights=WEIGHTS)
        self.assertNotIn('squid',result)
        self.assertTrue(all(a['combined_ev'] is None for a in result['actions']))

    def test_cash_and_bad_weights(self):
        regular=table(9,'river')
        self.assertEqual(run(regular,samples=8),run(regular,samples=8,squid_weights=WEIGHTS))
        out=evaluate(self.record,samples=8,multiway_baseline=True,squid_weights=[1]*8)
        self.assertEqual(out['status'],'unknown')

    def test_adaptive_and_refine(self):
        # Keep all candidate types but only sample once per small test batch.
        def small(record, **opts):
            n=opts['samples']
            opts['samples']=12
            return dict(run(record,**opts),samples=n)
        with patch('poker_ai_pro.precision56.run',side_effect=small):
            result=evaluate(self.record,multiway_baseline=True,squid_weights=WEIGHTS,budget=1000)
        self.check_accounting(result)
        with patch('poker_ai_pro.multi55.run',side_effect=small):
            result=refine(self.record, ('CALL',60), squid_weights=WEIGHTS, budget=1000)
        self.check_accounting(result)
