import unittest,json
from unittest.mock import patch
from poker_ai_pro.preflop_baseline import analyze
from poker_ai_pro.g54_offline_tree import evaluate
from poker_ai_pro.g54_preflop_approx import audited_snapshot
from tests.pf_spots import spots,spot

class Baseline(unittest.TestCase):
    def test_menu_and_db_independence(self):
        with patch("sqlite3.connect",side_effect=AssertionError):
            for name,r in spots():
                with self.subTest(name=name):
                    _,menu=audited_snapshot(r)
                    a=analyze(r,samples=5,iterations=4)
                    self.assertEqual(a['status'],'approximate',a.get('reason'))
                    self.assertAlmostEqual(sum(t['policy'] for t in a['actions']),1.)
                    self.assertEqual(a['profiles'],2**len(a['voters']))
                    self.assertIn('warnings',a)
                    json.dumps(a,allow_nan=False)
                    for t in a['actions']:
                        self.assertTrue(any(m['action_type']==t['action'] and m['min_amount']<=t['target']<=m['max_amount'] for m in menu))
                        if t['action']=='FOLD':
                            self.assertEqual(t['chip_interval'],[0,0])
    def test_untrusted(self):
        self.assertEqual(analyze({})['status'],'unknown')
        r=spot('bad',2,1)
        r['input_snapshot']['state']['hero_cards']=['As','As']
        self.assertEqual(analyze(r)['status'],'unknown')
    def test_squid(self):
        s=spot('squid',9,4)
        s['input_snapshot']['replay']['game']='classic-squid'
        a=analyze(s,samples=4,iterations=3)
        self.assertTrue(a['squid_unknown'])
        s['input_snapshot']['state'].update(squid_owners=['present']*7+['absent']*2,squid_remaining=1)
        self.assertEqual(analyze(s,samples=4,iterations=3)['metric'],'chip_plus_squid')
    def test_reproducible(self):
        r=dict(spots())['heads_up_jam']
        self.assertEqual(analyze(r,samples=60,seed=21),evaluate(r,samples=60,preflop_baseline=True))
    def test_blind_and_short_call(self):
        r=spot('allin_call',4,3,[(4,30),(1,None),(2,24)],overrides={2:27})
        a=analyze(r,samples=5,iterations=5)
        self.assertEqual(a['history'][2],[('call',4.)])
        self.assertNotIn(2,a['voters'])
