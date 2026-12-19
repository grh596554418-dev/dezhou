"""Frozen, anonymous A/312 replay prefix. No external videos or live panel required."""
import json
import unittest
from copy import deepcopy
from pathlib import Path

from poker_ai_pro.evidence61 import verify_evidence
from poker_ai_pro.retrieval58 import _validated, retrieve
from poker_ai_pro.review61 import CONTRACT


class Review61Tests(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[1] / 'poker_ai_pro_reports/fixture61.json'
        self.record = json.loads(path.read_bytes())

    def query(self, record, contract):
        before = deepcopy(record)
        result = retrieve(record, contract=contract, samples=8, seed=55)
        self.assertEqual(record, before)
        self.assertIsNone(result['recommendation'])
        return result

    def test_restricted_only(self):
        result = self.query(self.record, deepcopy(CONTRACT))
        self.assertEqual(result['level'], 'L1', result.get('match_reason'))
        self.assertTrue(result['rule_review']['accepted'])
        self.assertIs(result['rule_review']['platform_verified'], False)
        match = result['match']
        self.assertIs(match['formal'], False)
        self.assertEqual(match['node_id'], result['fingerprint'])
        self.assertAlmostEqual(sum(a['probability'] for a in match['policy']), 1)
        self.assertEqual(self.record['input_snapshot']['replay']['squid_rules_status'], 'UNVERIFIED')

    def test_old_path_stays_conditional(self):
        old = self.query(self.record, {'model': 'squid59'})
        self.assertEqual(old['match_reason'], 'unverified_squid_rules')
        self.assertEqual(old['level'], 'L3')
        self.assertIsNone(self.query(self.record, None)['match'])

    def test_contract_must_be_explicit_and_complete(self):
        for contract in ({'model': 'squid61'}, dict(CONTRACT, extra=True)):
            self.assertIsNone(self.query(self.record, contract)['match'])
        for term in set(CONTRACT) - {'model'}:
            with self.subTest(term=term):
                modified = deepcopy(CONTRACT)
                del modified[term]
                self.assertIsNone(self.query(self.record, modified)['match'])

    def test_evidence_binds_both_state_and_provenance(self):
        b, _, _, key = _validated(self.record)
        self.assertTrue(verify_evidence(key, b.provenance))
        self.assertFalse(verify_evidence(dict(key, pot=key['pot'] + 1), b.provenance))
        for name, value in [('source_sha256', 'f' * 64), ('hand_id', 'unknown'), ('frame', 313)]:
            with self.subTest(field=name):
                changed = dict(b.provenance, **{name: value})
                self.assertFalse(verify_evidence(key, changed))

    def test_reject_tampering_and_missing_observations(self):
        for path, value in [
            (('replay', 'frame'), 313),
            (('replay', 'squid_payment_rule', 'amount_per_recipient'), 5),
            (('replay', 'rake_cap'), 19),
            (('replay', 'rake_rate_bps'), 301),
            (('replay', 'legal_rule_profile', 'fold_without_wager'), False),
            (('replay', 'observed_squid', 'remaining'), 5),
            (('replay', 'observed_squid', 'ownership', 0), None),
            (('state', 'squid_remaining'), None),
            (('state', 'squid_owners', 0), 'present'),
        ]:
            with self.subTest(path=path):
                record = deepcopy(self.record)
                obj = record['input_snapshot']
                for part in path[:-1]:
                    obj = obj[part]
                self.assertNotEqual(obj[path[-1]], value)
                obj[path[-1]] = value
                self.assertIsNone(self.query(record, CONTRACT)['match'])


if __name__ == '__main__':
    unittest.main()
