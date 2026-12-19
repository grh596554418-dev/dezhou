from unittest import TestCase
from poker_ai_pro.offline_review.dynamic164 import Dynamic164
from poker_ai_pro.ledger163 import Ledger
from tests import test_dynamic164


class Rebuild226(TestCase):
    def setUp(self):
        self.f = test_dynamic164.DynamicEvidence()
        self.f.setUp()
        self.f.d = Dynamic164(6, panel_names=True)

    def test_rebuild_and_restore(self):
        f = self.f
        self.assertEqual(f.pair(1,6), 'verified')
        f.frame(2,8,gap=True)
        self.assertEqual(f.frame(3,9,(2,3))['status'],'blocked')
        self.assertEqual(f.frame(3,9,(2,3))['status'],'verified')
        ledger = f.d.ledger
        self.assertFalse(f.d._gap)
        self.assertEqual(ledger.events[-1]['kind'],'correct')
        self.assertEqual(ledger.current.remaining,6)
        self.assertEqual(Ledger.from_dict(ledger.as_dict()).current,ledger.current)
        self.assertEqual(f.frame(3,9,(2,3),cover=True)['status'],'verified')

    def test_away_holder(self):
        f = self.f
        self.assertEqual(f.pair(1,9,(9,)), 'verified')
        holder = f.d.ledger.seats[9]
        f.frame(2,8,gap=True)
        self.assertEqual(f.pair(3,8,(2,3),5),'verified')
        r = f.d.ledger.current
        self.assertIn(holder,r.holders & r.away)
        self.assertEqual(r.total,8)

    def test_reject_partial_or_unbalanced(self):
        f = self.f
        self.assertEqual(f.pair(1,6), 'verified')
        f.frame(2,8,gap=True)
        self.assertEqual(f.pair(3,9,(2,3),unknown=(4,)),'blocked')
        self.assertEqual(f.pair(3,9,(2,3),7),'blocked')
        self.assertTrue(f.d._gap)
        self.assertEqual(len(f.d.ledger.events),1)
