from tempfile import TemporaryDirectory
from copy import deepcopy
from unittest import TestCase
from poker_ai_pro import quality125 as audit, training121


class Review(TestCase):
    def test_actual_report_and_no_outcome_dependency(self):
        with TemporaryDirectory() as ledger:
            r=training121.run(301,1,samples=4,seat=7,ledger=ledger)
        saved=deepcopy(r)
        out=audit.analyze(r)
        self.assertEqual(saved,r)
        self.assertEqual(out["decisions"],r["decisions"])
        self.assertEqual(len(out["flags"]),r["decisions"])
        r["units"][0]["games"][0]["chips"]+=500
        self.assertEqual(audit.analyze(r),out)
        self.assertEqual(next(audit.spots(r))["board"],())

    def test_disallow_stale_action(self):
        with TemporaryDirectory() as ledger:
            r=training121.run(302,1,samples=4,seat=7,ledger=ledger)
        r["units"][0]["games"][0]["log"][0]["decision_index"]+=1
        with self.assertRaises(ValueError):
            audit.analyze(r)
