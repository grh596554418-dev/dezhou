import unittest
from unittest.mock import patch

from poker_ai_pro.multi55 import run
from poker_ai_pro.stress59 import solve
from tests.spots55 import spots, table


def classic(street):
    record = table(9, street)
    snap = record['input_snapshot']
    snap['replay']['game'] = 'classic-squid'
    snap['state'].update(squid_owners=['absent']*4 + ['present']*5, squid_remaining=3)
    return record


class Stress59(unittest.TestCase):
    def test_three_independent_valuations(self):
        saw_positive_check = False
        saw_change = False
        for record in [classic(s) for s in ('flop', 'turn', 'river')] + [dict(spots())['classic_squid']]:
            hero = record['input_snapshot']['replay']['hero_seat']
            with patch('poker_ai_pro.stress59.run', wraps=run) as draw:
                result = solve(record, samples=48, seed=135)
                draw.assert_called_once()
            self.assertEqual(result['profiles'], 3)
            for column, weight in enumerate((.25, 1, 4)):
                weights = [1]*9
                weights[hero-1] = weight
                direct = run(record, samples=48, seed=135, squid_weights=weights)
                self.assertEqual(len(result['matrix']), len(direct['actions']))
                for i, action in enumerate(direct['actions']):
                    self.assertEqual(result['moves'][i], [action['action'], action['target']])
                    row = result['matrix'][i]
                    self.assertAlmostEqual(row[column], action['combined_ev'])
                    if column == 1:
                        self.assertEqual(result['errors'][i], action['standard_error'])
                    if action['action'] in ('FOLD', 'CHECK'):
                        self.assertAlmostEqual(row[column], action['chip_ev'])
                        saw_positive_check |= action['action'] == 'CHECK' and action['chip_ev'] > 0
                    saw_change |= max(row) - min(row) > .01
        self.assertTrue(saw_positive_check)
        self.assertTrue(saw_change)

    def test_incomplete_and_out_of_scope(self):
        for record in (table(9, 'turn'), classic('preflop'), None):
            with self.assertRaises(ValueError):
                solve(record, samples=8)
        for remaining in (None, 4):
            record = classic('turn')
            record['input_snapshot']['state']['squid_remaining'] = remaining
            with self.assertRaises(ValueError):
                solve(record, samples=8)
        for params in (dict(seed=-1), dict(samples=1)):
            with self.assertRaises(ValueError):
                solve(classic('river'), **params)
