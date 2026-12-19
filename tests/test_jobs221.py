"""Decision identity and auditable, one-shot worker transitions."""
from contextlib import closing
from copy import deepcopy
from threading import Event
from unittest import TestCase

from poker_ai_pro.offline_review.training_capture import TrainingAdvice
from tests.test_advice184 import fixture, model


class Jobs221(TestCase):
    def test_provenance_retained_without_restarting_the_worker(self):
        row=fixture()
        r=row["input_snapshot"]["replay"]
        r["reviewed_player_ids"]={"5":45}
        changed=deepcopy(row)
        snap=changed["input_snapshot"]
        snap["state"].update(revision=500,evidence="desktop:2000",valid_until_ns=500)
        snap["replay"].update(frame=2000,state_version=500,timestamp="later")
        snap["replay"]["history_evidence"]["5"]["canonical_name"]="corrected"
        with closing(TrainingAdvice(evaluate_tree=lambda *a,**kw:model())) as ad:
            ad.update(row)
            ad.job.result(timeout=5)
            self.assertTrue(ad.compatible221(changed))
            ad.update(changed)
            self.assertEqual(ad.job_snapshot,row["input_snapshot"])
            self.assertEqual(ad.rendered[1]["frame"],r["frame"])
            snap["replay"]["history_evidence"]["5"]["opportunities"]=[]
            self.assertFalse(ad.compatible221(changed))
            ad.update(changed)
            self.assertEqual(ad.jobs221.snapshot()["counts"]["started"],2)
            events=ad.jobs221.drain()
            self.assertEqual([e["reason"] for e in events if e["event"]=="started"],["initial","profiles"])
            ad.job.result(timeout=5)
            ad.update(changed)
            ad.jobs221.drain()
            self.assertFalse(ad.jobs221.drain())

    def test_deadline_does_not_slide_on_reuse(self):
        now=[0]
        with closing(TrainingAdvice(clock=lambda:now[0],evaluate_tree=lambda *a,**kw:model())) as ad:
            row=fixture()
            ad.update(row)
            ad.job.result(timeout=5)
            for now[0] in (7,8,9):
                ad.update(row)
            self.assertEqual(ad.decision["status"],"expired")
            self.assertFalse(ad.compatible221(row))
            self.assertEqual(ad.jobs221.snapshot()["counts"],dict(started=1,reused=1,completed=1,
                                                                  cancelled=0,adopted=1,expired=1))

    def test_changing_rules_or_board_disowns_pending_work(self):
        entered,release=Event(),Event()
        def slow(*args,**kw):
            entered.set()
            release.wait(5)
            return model()
        with closing(TrainingAdvice(evaluate_tree=slow)) as ad:
            try:
                row=fixture()
                ad.update(row)
                self.assertTrue(entered.wait(3))
                row["input_snapshot"]["replay"]["range_conditioning"]["profile"]=None
                self.assertFalse(ad.compatible221(row))
                ad.update(row)
                row["input_snapshot"]["state"]["visible_cards"]=["Ac","As","Ah"]
                ad.update(row)
                ad.update(None)
                self.assertEqual([e["reason"] for e in ad.jobs221.drain() if e["event"]=="cancelled"],
                                 ["rules","cards","ledger_unavailable"])
                self.assertIsNone(ad.rendered)
            finally:
                release.set()
