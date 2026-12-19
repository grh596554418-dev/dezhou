import json,unittest
from copy import deepcopy
from unittest.mock import patch
from tests.spots55 import spots,table,_build
from poker_ai_pro.multi55 import analyze,run
from poker_ai_pro.g54_offline_tree import evaluate


class Multi55(unittest.TestCase):
    def test_all_streets(self):
        with patch('sqlite3.connect',side_effect=AssertionError):
            for n in range(2,10):
                for street in ('preflop','flop','turn','river'):
                    record=table(n,street)
                    result=evaluate(record,multiway_baseline=True,samples=8)
                    self.assertEqual(result['active'],n)
                    self.assertAlmostEqual(sum(v['share'] for v in result['equity'].values()),1.)
                    json.dumps(result,allow_nan=False)
                    for row in result['actions']:
                        self.assertAlmostEqual(sum(row['seat_chip_ev'].values())+row['average_rake'],
                                               record['input_snapshot']['state']['pot'])
    def test_prior_callers(self):
        d=dict(spots())
        a=run(d['facing_multiple_calls'],samples=16)
        self.assertEqual((a['prior_increases'],a['prior_callers']),(1,2))
        self.assertEqual(run(d['facing_open'],samples=16)['prior_callers'],0)
    def test_inheritance(self):
        r=dict(spots())['to_heads_up']
        a=run(r,samples=16)
        self.assertTrue(a['inherited_from_multiway'])
        self.assertEqual(set(a['ranges']['seats']),{1,2})
        self.assertEqual(a['ranges']['seats'][1]['actions'][0]['kind'],'call')
        self.assertEqual(a['ranges']['seats'][2]['actions'][0]['amount'],36)
        self.assertTrue(any(x['hu_projection_draws'] for x in a['actions']))
        alt=deepcopy(r)
        alt['input_snapshot']['replay'].update(river='7s',folds=[1],winner=2)
        self.assertEqual(a,run(alt,samples=16))
        alt['input_snapshot']['replay']['panel_route'][-1]['evidence']='1:99999:bad'
        self.assertEqual(analyze(alt,samples=16)['status'],'unknown')
    def test_two_short_stacks(self):
        r=dict(spots())['river_sidepots']
        row=run(r,samples=125,focus=('CALL',60))['actions'][0]
        self.assertEqual(row['side_pot_rate'],1.)
        self.assertEqual(row['average_rake'],10.)
        self.assertEqual([p['gross'] for p in row['example']['pots']],[93,90,168])
        for p in row['example']['pots']:
            self.assertTrue(set(p['winners'])<=set(p['eligible']))
        self.assertNotIn(3,row['seat_chip_ev'])
    def test_four_to_two_identical_current_state(self):
        reports=[]
        states=[]
        for lead in ('flop','turn'):
            lines=dict(preflop=[(4,18),(1,18),(2,18),(3,18)],
                       flop=[(2,0),(3,None),(4,None),(1,0)],
                       turn=[(2,0),(1,0)],river=[(2,0)])
            if lead=='turn':
                # Fold only against a wager. Keep all four seats through flop.
                lines['flop']=[(2,0),(3,0),(4,0),(1,0)]
            lines[lead]=[(2,36),(3,None),(4,None),(1,36)]
            r=_build('same',4,1,'river',lines)
            states.append(r['input_snapshot']['state'])
            a=run(r,samples=12)
            self.assertTrue(a['inherited_from_multiway'])
            reports.append(a['ranges']['comparisons'][2]['hero_equity'])
        self.assertEqual(*states)
        self.assertNotAlmostEqual(*reports)
    def test_squid(self):
        r=dict(spots())['classic_squid']
        a=run(r,samples=48)
        self.assertEqual(a['actions'][0]['squid_delta'],0.)
        self.assertTrue(all(t['combined_ev'] is not None for t in a['actions']))
        r['input_snapshot']['state']['squid_remaining']=3
        self.assertTrue(all(t['combined_ev'] is None for t in run(r,samples=8)['actions']))
