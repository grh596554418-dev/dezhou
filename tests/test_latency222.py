"""Only unchanged, already checked estimates can skip the matrix recheck."""
from contextlib import closing
from unittest import TestCase
from unittest.mock import patch

from coverage73 import classic
from poker_ai_pro.base73 import run
from poker_ai_pro.offline_review import training_capture as tc
from tests.test_advice184 import fixture, model


class Latency222(TestCase):
    def test_matrix_checked_once_at_adoption_and_again_on_mutation(self):
        row=classic("turn",3)
        row["ledger_status"]="READY"
        data=run(row,refine=False,samples=20)
        def engine(*args,**kwargs):
            self.assertEqual(kwargs["samples"],400)
            return data
        with closing(tc.TrainingAdvice(evaluate_tree=engine,clock=lambda:0)) as ad, \
                patch.object(tc.theory81,"check",wraps=tc.theory81.check) as check:
            ad.update(row)
            raw=ad.job.result(timeout=5)
            first=ad.update(row)
            self.assertEqual(ad.decision["status"],"ready")
            self.assertEqual(check.call_count,2)  # worker and independent adoption
            count=ad.reused222
            for _ in range(30):
                self.assertEqual(ad.update(row),first)
            self.assertEqual(ad.reused222-count,30)
            self.assertEqual(check.call_count,2)
            raw["baseline"]["solution"]["dual"][0]=float("nan")
            ad.update(row)
            self.assertEqual(check.call_count,3)
            self.assertEqual(ad.decision["status"],"verification_failed")
            self.assertEqual(ad.decision["actions"],[])
            self.assertIsNone(ad._verified222)

    def test_stable_view_does_not_extend_deadline_or_survive_turn_end(self):
        now=[0]
        row=fixture()
        with closing(tc.TrainingAdvice(clock=lambda:now[0],evaluate_tree=lambda *a,**kw:model())) as ad:
            ad.update(row)
            ad.job.result(timeout=5)
            ad.update(row)
            ad.update(row)
            self.assertGreater(ad.reused222,0)
            now[0]=8
            ad.update(row)
            self.assertEqual(ad.decision["status"],"expired")
            self.assertIsNone(ad._verified222)
            ad.update(fixture("new"))
            ad.job.result(timeout=5)
            ad.update(fixture("new"))
            ad.update(None)
            self.assertFalse(ad.decision["actions"])
            self.assertIsNone(ad._verified222)
