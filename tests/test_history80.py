import json
from itertools import product
from unittest import TestCase
from unittest.mock import patch

from poker_ai_pro.history import calibration77
from tests.test_profiles77 import event, query, sample


class DecisionIndex(TestCase):
    def test_preserves_context_levels_masses_and_audit_order(self):
        rows = sample() + [event(i, 5, "raise", seq=7, position="SB", depth=None) for i in range(37)]
        rows += [event(3, 8, seq=7), event(0), event(0), event(37, 4, active=2)]
        for street in ("preflop", "flop", "turn", "river"):
            raw = [dict(row, street=street) for row in rows]
            snapshot = calibration77.prepare(raw, street)
            for active, prior, pos, depth, player in product(
                    (2, 3, 6), (True, False), ("BB", "SB", None), ("<=100bb", None), (1, 5, None)):
                args = dict(street=street, active=active, prior=prior, position=pos, depth=depth, player=player)
                expected = query(raw, **args)
                actual = query(snapshot, **args)
                self.assertEqual(actual, expected)
                self.assertEqual(json.dumps(actual), json.dumps(expected))

    def test_snapshot_owns_inputs_and_returned_audits_do_not_alias(self):
        raw = sample()
        first = calibration77.prepare(raw, "flop")
        expected = query(raw)
        for r in raw:
            r["action"] = "raise"
        other = calibration77.prepare(raw, "flop")
        self.assertEqual(query(other), query(raw))
        self.assertNotEqual(query(first), query(other))
        evidence = query(first)[2]
        evidence["simulated_uses"] = 999
        evidence["group_rate"]["fold"] = -1
        evidence["personal_validation"].clear()
        self.assertEqual(query(first), expected)
        with self.assertRaises(ValueError):
            query(first, street="turn")

    def test_time_identity_and_cutoff_do_not_cross_evaluations(self):
        raw = sample()
        recent = calibration77.prepare(raw, "flop")
        early = calibration77.prepare(raw[:-1], "flop")
        self.assertGreater(query(recent)[1][0], 0.)
        self.assertEqual(query(early)[1][0], 0.)
        self.assertEqual(query(recent, player=True)[1][0], 0.)
        self.assertEqual(query(recent, player=None), query(raw, player=None))
        self.assertEqual(query(early), query(raw[:-1]))
        self.assertEqual(query(recent), query(raw))
        self.assertEqual(len(recent), len(raw))
        self.assertFalse(calibration77.prepare([], "flop"))
        self.assertTrue(calibration77.prepare([dict(street="flop")], "flop"))

    def test_no_repeated_scan_or_revalidation_of_same_context(self):
        raw = sample()
        with (patch.object(calibration77, "_events", wraps=calibration77._events) as scan,
              patch.object(calibration77, "_validate", wraps=calibration77._validate) as validate):
            index = calibration77.prepare(raw, "flop")
            for _ in range(10):
                self.assertTrue(query(index, depth=None)[1][0])
                self.assertTrue(query(index, depth=">100bb")[1][0])
            self.assertEqual(scan.call_count, 1)
            self.assertEqual(validate.call_count, 1)
