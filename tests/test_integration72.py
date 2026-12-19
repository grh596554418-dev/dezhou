from unittest import TestCase
from unittest.mock import patch
from tests.spots55 import table
from poker_ai_pro.g54_offline_tree import evaluate
from poker_ai_pro.offline_review.training_capture import display
from accept64 import cases

class Integration(TestCase):
    def test_legacy_preserved_and_no_invented_river(self):
        for n in (2,4,9):
            r=table(n,'preflop')
            self.assertEqual(evaluate(r,samples=12),evaluate(r,samples=12,continuation=True))
        for _,r in list(cases())[:2]:
            self.assertIn("enumeration",evaluate(r,refine=True,continuation=True))
        q=evaluate(table(4,'river'),samples=80,continuation=True)
        self.assertGreater(q['future72']['current_open'],0)
        self.assertFalse(any('paths' in k for k in q['future72']))

    def test_street_order_and_fold_path(self):
        for n in range(2,10):
            q=evaluate(table(n,'flop'),samples=30,continuation=True)
            self.assertGreater(q['future72']['turn_bet_paths'],0)
            self.assertGreater(q['future72']['river_bet_paths'],0)
            self.assertEqual(q['response_model'],'postflop_v72')
            self.assertEqual(sum(b['count'] for b in q['all_in_branches'].values()),30)
        q=evaluate(table(5,'turn'),samples=40,continuation=True)
        self.assertNotIn('turn_paths',q['future72'])
        self.assertGreater(q['future72']['river_bet_paths'],0)

    def test_fixed_menu_ranges_seed_and_settlement(self):
        from accept67 import example
        r=example(4,'flop')
        a=evaluate(r,samples=80)
        b=evaluate(r,samples=80,continuation=True)
        self.assertEqual(b,evaluate(r,samples=80,continuation=True))
        self.assertEqual(a['ranges'],b['ranges'])
        self.assertEqual([(x['action'],x['target']) for x in a['actions']],[(x['action'],x['target']) for x in b['actions']])
        self.assertNotEqual([x['total_ev'] for x in a['actions']],[x['total_ev'] for x in b['actions']])
        for x in b['actions']:
            self.assertAlmostEqual(x['total_ev'],x['chip_ev']+x['squid_ev'])
            if x['action']=='FOLD':
                self.assertEqual(x['total_ev'],0)
                self.assertGreater(x['trace']['turn_paths'],0)
        self.assertIn('后续街下注',display(b))

    def test_compare_check_lines_once_not_per_draw(self):
        q=evaluate(table(4,'turn'),samples=120,continuation=True)
        plan=q['future72']['check_comparison']
        check,=[r for r in q['actions'] if r['action']=='CHECK']
        self.assertEqual(max(plan['normal'],plan['no_invest']),check['total_ev'])
        self.assertEqual(q['ev_reference'],'CHECK')
        self.assertEqual(plan['normal'],0)
        self.assertGreaterEqual(check['total_ev'],0)
        self.assertNotIn('CHECK_FREE',display(q))
        self.assertFalse(any(r['action']=='CHECK_FREE' for r in q['actions']))

    def test_no_aggression_at_zero_cap(self):
        q=evaluate(table(4,'turn'),samples=32,max_raises=0,continuation=True)
        self.assertEqual(q['future72'].get('current_open',0),0)
        self.assertGreater(q['future72']['river_paths'],0)
        self.assertEqual(q['future72'].get('river_bet_paths',0),0)

