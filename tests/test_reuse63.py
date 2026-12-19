"""Compare the two-run retrieval path to independent direct matrix construction."""
from unittest import TestCase
from unittest.mock import patch

from poker_ai_pro import dynamic62, multi55, stress59
from poker_ai_pro.retrieval58 import retrieve
from tests.spots55 import table
from tests.test_general62 import royal


class Reuse63Tests(TestCase):
    def test_neutral_and_holdout_draw_once_each(self):
        for street in ('flop', 'turn', 'river'):
            with self.subTest(street=street):
                record = table(9, street)
                snapshot = record['input_snapshot']
                snapshot['replay']['game'] = 'classic-squid'
                snapshot['state'].update(squid_remaining=6, squid_owners=['present']*2+['absent']*7)
                with patch.object(multi55, 'run', wraps=multi55.run) as neutral, \
                     patch.object(stress59, 'run', wraps=stress59.run) as validation:
                    out = retrieve(record, samples=8, seed=777, generalize=True)
                    self.assertEqual(neutral.call_count, 1)
                    self.assertEqual(validation.call_count, 1)
                    self.assertEqual(neutral.call_args.kwargs['seed'], 777)
                    self.assertEqual(validation.call_args.kwargs['seed'], 1000780)
                self.assertEqual(out['generalization']['status'], 'unstable')
                self.assertEqual(out['generalization'], dynamic62.solve(record, samples=8, seed=777))
                self.assertEqual(out['math'], multi55.run(record, samples=8, seed=777))

    def test_reject_mismatched_seed_and_no_public_injection(self):
        record = royal(True)
        run = multi55.run(record, samples=8, seed=9)
        with self.assertRaises(ValueError):
            stress59._matrix(record, 8, 10, run)
        for solve in (stress59.solve, dynamic62.solve):
            with self.assertRaises(TypeError):
                solve(record, samples=8, seed=9, neutral=run)
