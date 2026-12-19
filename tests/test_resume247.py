from contextlib import closing
from types import SimpleNamespace
from unittest import TestCase

from poker_ai_pro.offline_review.training_capture import TrainingAdvice, WAITING
from tests.test_advice184 import fixture, model


class Resume247(TestCase):
    def start(self,ui):
        row = fixture("h")
        state,replay = (row["input_snapshot"][k] for k in ("state","replay"))
        ui.update(row)
        job = ui.job
        job.result(timeout=5)
        ui.update(row)
        self.assertEqual(ui.decision["status"],"ready")
        ui.remember247(row,SimpleNamespace(frame_id=state["evidence"],capture_ns=100))
        for _ in range(3):
            ui.clear("occluded247")
            self.assertIsNone(ui.rendered)
            self.assertIsNone(ui.job)
            self.assertEqual(ui.decision["text"],WAITING)
        replay["resume247"] = dict(source_frame=state["evidence"],source_ns=100,
                                   frame="desktop:1669",capture_ns=2_500_000_100)
        state["evidence"] = "desktop:1669"
        replay["frame"] = 1669
        return row,job

    def test_same_completed_value_is_rechecked_without_restart(self):
        now = [0.]
        with closing(TrainingAdvice(clock=lambda:now[0],evaluate_tree=lambda *a,**k:model())) as ui:
            now[0]=6
            row,job = self.start(ui)
            now[0]=8.5
            ui.update(row)
            self.assertIs(ui.job,job)
            self.assertEqual(ui.resumed247,1)
            self.assertEqual(ui.decision["resume247"]["frame"],"desktop:1669")
            self.assertEqual(ui.jobs221.snapshot()["counts"]["started"],1)
            self.assertEqual(ui.decision["status"],"ready")
            now[0]=9
            ui.update(row)
            self.assertEqual(ui.decision["status"],"expired")

    def test_unsafe_reuse_is_rejected(self):
        for fault in ("hand","street","actor","money","route","lost","late","clock","source","tampered"):
            with self.subTest(fault=fault):
                now = [0.]
                with closing(TrainingAdvice(clock=lambda:now[0],evaluate_tree=lambda *a,**k:model())) as ui:
                    row,job = self.start(ui)
                    state,replay = (row["input_snapshot"][k] for k in ("state","replay"))
                    proof = replay["resume247"]
                    if fault=="hand":
                        state["hand_id"]=replay["hand_id"]="other"
                    elif fault=="street":
                        state["street"]="flop"
                    elif fault=="actor":
                        state["actor"]=8
                    elif fault=="money":
                        state["pot"]+=1
                    elif fault=="route":
                        replay["panel_route"].append(dict(seat=3,street="preflop",kind="fold"))
                    elif fault=="lost":
                        ui.clear("occupant_changed")
                    elif fault=="late":
                        proof["capture_ns"]+=1_000_000_000
                    elif fault=="clock":
                        now[0]=4
                    elif fault=="source":
                        proof["source_frame"]="other"
                    elif fault=="tampered":
                        job.result()["actions"][0]["target"]=10
                    ui.update(row)
                    self.assertEqual(ui.resumed247,0)
                    self.assertIsNot(ui.job,job)
