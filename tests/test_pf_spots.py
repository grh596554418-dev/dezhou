import unittest
from poker_ai_pro.g54_preflop_approx import audited_snapshot
from tests.pf_spots import spots


class FixtureAudit(unittest.TestCase):
    def test_legality(self):
        menus = {}
        for name, record in spots():
            with self.subTest(name=name):
                bound, legal = audited_snapshot(record)
                self.assertTrue(legal)
                menus[name] = {row['action_type'] for row in legal}
                if name.startswith('position_'):
                    self.assertEqual(bound.provenance['position'], name[9:])
        self.assertEqual(len(menus), 25)
        self.assertIn('CHECK', menus['position_BB'])
        self.assertNotIn('RAISE', menus['short_call'])
        self.assertNotIn('RAISE', menus['multi_allin_closed'])
        self.assertIn('RAISE', menus['multi_allin_reopened'])
