from copy import deepcopy
from unittest import TestCase
from poker_ai_pro.base73 import run
from poker_ai_pro.offline_review.recheck150 import recheck,describe
from tests.spots55 import table


class Recheck(TestCase):
    def test_replay_verified_without_mutating_display(self):
        record=table(2,"river")
        original=run(record,samples=400,refine=False,sampling_risk=True)
        frozen=deepcopy(original)
        report=recheck(record,original,seeds=(79,))
        self.assertEqual(original,frozen)
        self.assertTrue(report["trials"][0]["verified"])
        self.assertIn("种子 79",describe(report))

    def test_reject_duplicate_and_stale_input(self):
        record=table(3,"flop")
        q=run(record,samples=8,refine=False)
        for seeds in ((21,),(79,79),()):
            with self.assertRaises(ValueError):
                recheck(record,q,seeds=seeds)
        record["input_snapshot"]["state"]["pot"]+=1
        with self.assertRaises(ValueError):
            recheck(record,q)
