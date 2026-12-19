import unittest

from poker_ai_pro.g54_offline_tree import evaluate
from poker_ai_pro.pf_refine52 import compute
from tests.spots55 import table


def classic(street):
    record=table(9,street)
    snap=record['input_snapshot']
    snap['replay']['game']='classic-squid'
    snap['state'].update(squid_remaining=3,squid_owners=['absent']*4+['present']*5)
    return record


class Street57(unittest.TestCase):
    def test_preflop(self):
        r=classic('preflop')
        def calc(weights):
            return compute(r,budget=48,iterations=2,squid_weights=weights)
        a=calc(None)
        b=calc([1,1,1,7,1,1,1,1,1])
        self.assertLess(b['squid_forecast']['payer'][4],a['squid_forecast']['payer'][4])
        self.assertEqual([x['chip_interval'] for x in a['actions']],
                         [x['chip_interval'] for x in b['actions']])
        self.assertNotEqual(a['actions'][0]['squid_interval'],b['actions'][0]['squid_interval'])
        r['input_snapshot']['state']['squid_remaining']=2
        u=calc(None)
        self.assertTrue(u['squid_unknown'])
        self.assertTrue(all(x['squid_interval'] is None for x in u['actions']))

    def test_postflop(self):
        r=classic('river')
        def calc(weights):
            return evaluate(r,postflop_baseline=True,samples=64,squid_weights=weights)
        a=calc(None)
        b=calc([1,6,1,1,1,1,1,1,1])
        self.assertLess(b['squid_forecast']['payer'][2],a['squid_forecast']['payer'][2])
        self.assertTrue(any(x['squid_delta']!=y['squid_delta'] for x,y in zip(a['actions'],b['actions'])))
        for x,y in zip(a['actions'],b['actions']):
            self.assertEqual(x['chip_ev'],y['chip_ev'])
            self.assertAlmostEqual(y['combined_ev'],y['chip_ev']+y['squid_delta'])
            if y['action']=='CHECK':
                self.assertEqual(y['squid_delta'],0.)
        r['input_snapshot']['replay']['game']='standard'
        self.assertEqual(calc(None),calc([1,6,1,1,1,1,1,1,1]))
