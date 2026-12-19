import unittest,json
from squid_long6 import *
from theory01 import Kuhn,audit
class Offline(unittest.TestCase):
    def test_kuhn(self):
        for r in json.loads(Path('poker_ai_pro_reports/theory01/kuhn.json').read_text())['runs']:
            self.assertEqual(len(r['policy']),12)
            a=audit(Kuhn(),r['policy'])
            self.assertLess(abs(a['value']+1/18),.0001)
            self.assertLess(a['exploitability'],.003)
    def test_rule(self):
        self.assertEqual(advance([1,2],[3],[1]),{1,2})
        self.assertEqual(advance([1,2],[1,2]),{1,2})
        self.assertEqual(advance([1,2],[1]),{2})
        self.assertEqual(settle(2),[36,-288]+[36]*7)
        with self.assertRaises(ValueError):advance([1,2],None)
    def test_symmetry(self):
        r=Round(opportunity([1]*9))
        for k in range(2,10):
            v=r.value(SEATS[:k])
            self.assertAlmostEqual(v['loser'][0],1/k)
            self.assertAlmostEqual(sum(v['ev']),0)
        a=r.action([1,2],[(1,[0]*9,[1])])
        self.assertAlmostEqual(a['total'][0],162)
        self.assertAlmostEqual(sum(a['total']),0)
    def test_clock(self):
        r=Round(lambda m,h:[.2,.3]+[0]*7)
        self.assertAlmostEqual(r.value([1,2],2)['unfinished'],.25)
        self.assertIsNone(r.action([1,2],[(1,[0]*9,[1])],1)['total'])
        self.assertAlmostEqual(r.value([1,2])['loser'][1],.4)
        self.assertIsNone(r.value([3,4])['ev'])
    def test_mc(self):
        for x in json.loads(Path('poker_ai_pro_reports/squid_long6/result.json').read_text())['rows']:
            self.assertLess(x['mc']['max_abs'],.02)
            self.assertAlmostEqual(sum(x['dp']['settled_component']),0)
