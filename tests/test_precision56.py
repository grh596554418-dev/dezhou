import math
import unittest
from unittest.mock import patch

from poker_ai_pro.g54_offline_tree import evaluate
from poker_ai_pro.multi55 import run
from poker_ai_pro.precision56 import assemble, plan, ranking
from tests.spots55 import spots, table


def bet(target, ev, se=1.0):
    return dict(action='BET', target=target, combined_ev=ev,
                standard_error=se, high_sampling_error=se > 1.5)


class Precision56(unittest.TestCase):
    def test_close_and_tied(self):
        # A 3-chip gap clears the unadjusted two-action test, but not three pairs.
        result = ranking([bet(12, 8), bet(18, 11), bet(36, -1)])
        self.assertEqual(result['status'], 'unresolved')
        self.assertIsNone(result['winner'])
        self.assertEqual(result['pair_count'], 3)
        self.assertAlmostEqual(result['comparisons'][0]['standard_error'], math.sqrt(2))
        self.assertLess(result['comparisons'][0]['lower'], 0)
        self.assertIsNone(ranking([bet(12, 2, 0), bet(18, 2, 0)])['winner'])

    def test_separated(self):
        result = ranking([bet(12, -1), bet(18, 9), bet(36, 2)])
        self.assertEqual(result['status'], 'separated')
        self.assertEqual(result['winner'], dict(action='BET', target=18))
        self.assertTrue(all(pair['lower'] > 0 for pair in result['comparisons']))

    def test_limits_and_blind_scaling(self):
        self.assertEqual(plan(bet(12, 1, 0), 6), 1000)
        self.assertEqual(plan(bet(12, 1, 2), 6), math.ceil(1000 * (2 / 1.14)**2))
        self.assertGreater(plan(bet(12, 1, 2), 4), plan(bet(12, 1, 2), 6))
        self.assertEqual(plan(bet(12, 1, 50), 6), 300000)
        for budget in [999, 1000.0, 500001]:
            with self.assertRaises(ValueError):
                plan(bet(12, 1), 6, budget)

    def test_budget_shortfall_no_winner_and_no_pilot_pooling(self):
        pilot = dict(samples=1000, seed=42, actions=[bet(12, 50, 10), bet(18, 0)])
        rows = [dict(bet(12, -12, 2), samples=1000, seed=1000045),
                dict(bet(18, 20, 1.5), samples=1000, seed=2000048)]
        out = assemble(pilot, rows, 6, 1000)
        self.assertFalse(out['precision']['achieved'])
        self.assertTrue(out['actions'][0]['budget_limited'])
        self.assertEqual(out['actions'][0]['combined_ev'], -12)
        self.assertTrue(out['actions'][1]['achieved'])
        self.assertEqual(out['ranking']['status'], 'high_sampling_error')
        self.assertIsNone(out['ranking']['winner'])
        for invalid in [rows[::-1], rows[:1], [dict(rows[0], seed=42), rows[1]],
                        [rows[0], dict(rows[1], samples=999)], [bet(12, 3), rows[1]]]:
            with self.assertRaises(ValueError):
                assemble(pilot, invalid, 6, 1000)

    def test_corrupted_error_never_declares_a_winner(self):
        for error in [None, -1, math.inf, math.nan]:
            row = bet(12, 20)
            if error is None:
                del row['standard_error']
            else:
                row['standard_error'] = error
            result = ranking([row, bet(18, 0)])
            self.assertEqual(result['status'], 'high_sampling_error')
            self.assertIsNone(result['winner'])

    def test_unknown_squid_not_ranked_on_chip_ev(self):
        record = dict(spots())['classic_squid']
        record['input_snapshot']['state']['squid_remaining'] = 3
        rows = run(record, samples=12)['actions']
        self.assertTrue(all(r['combined_ev'] is None for r in rows))
        result = ranking(rows)
        self.assertEqual(result['status'], 'missing_ev')
        self.assertIsNone(result['winner'])

    def test_fixed_samples_keep_existing_path(self):
        record = table(2, 'river')
        with patch('poker_ai_pro.precision56.adaptive', side_effect=AssertionError):
            actual = evaluate(record, multiway_baseline=True, samples=12, seed=56)
        self.assertEqual(actual, run(record, samples=12, seed=56))
        self.assertNotIn('precision', actual)

    def test_default_entry_reproducible_independent_streams(self):
        record = table(2, 'river')
        args = dict(multiway_baseline=True, budget=1000, seed=56)
        out = evaluate(record, **args)
        self.assertEqual(out, evaluate(record, **args))
        rows = out['actions']
        self.assertGreater(len(rows), 1)
        self.assertEqual(out['precision']['main_samples'], 1000 * len(rows))
        seeds = {row['seed'] for row in rows}
        self.assertEqual(len(seeds), len(rows))
        self.assertNotIn(out['precision']['pilot_seed'], seeds)
        row = rows[-1]
        direct = run(record, samples=row['samples'], seed=row['seed'],
                     focus=(row['action'], row['target']))['actions'][0]
        for field in ('combined_ev', 'standard_error'):
            self.assertEqual(row[field], direct[field])
