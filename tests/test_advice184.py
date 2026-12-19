"""Integration checks for replacing requests without reusing prior evidence."""
from concurrent.futures import CancelledError
from contextlib import closing
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase
from unittest.mock import patch

from poker_ai_pro import g54_offline_tree
from poker_ai_pro.offline_review.training_capture import TrainingAdvice


def fixture(hand=None):
    row = json.loads(Path(__file__).with_name("offline_solver_fixture.json").read_bytes())["preflop"]
    if hand is not None:
        for key in ("state", "replay"):
            row["input_snapshot"][key]["hand_id"] = hand
    return dict(row, ledger_status="READY")


def model():
    return dict(actions=[dict(action="FOLD",target=0,total_ev=0,chip_ev=0)],
                profile_snapshot=None,ranges={},history_responses={},history_fallback="sample")


class Scheduling(TestCase):
    def test_slow_active_then_many_hands_runs_only_latest(self):
        entered, release = Event(), Event()
        seen = []
        def delayed(record, **kw):
            hand = record["input_snapshot"]["state"]["hand_id"]
            seen.append(hand)
            if hand == "a":
                entered.set()
                release.wait(5)
            return model()
        with closing(TrainingAdvice(evaluate_tree=delayed)) as ui:
            try:
                ui.update(fixture("a"))
                active = ui.job
                self.assertTrue(entered.wait(3))
                ui.clear()
                self.assertIsNone(ui.job)
                for i in range(40):
                    ui.update(fixture(str(i)))
                    self.assertTrue(ui.pending)
                    self.assertEqual(ui.decision["actions"], [])
                    if i:
                        self.assertTrue(previous.cancelled())
                    previous = ui.job
                ui.update(fixture("39"))
                self.assertIs(ui.job,previous)
            finally:
                release.set()
            with self.assertRaises(CancelledError):
                active.result(timeout=3)
            previous.result(timeout=3)
            ui.update(fixture("39"))
            self.assertEqual(seen, ["a","39"])
            self.assertEqual(ui.decision["status"], "ready")
            self.assertEqual(ui.rendered[1]["hand_id"],"39")
            ui.update(fixture("40"))
            self.assertNotEqual(ui.job, previous)

    def test_real_solver_abandons_rollout_after_revocation(self):
        entered, release = Event(), Event()
        original = g54_offline_tree.mask_showdown
        def hold(*args):
            entered.set()
            release.wait(10)
            return original(*args)
        with closing(TrainingAdvice()) as ui, patch.object(g54_offline_tree,"mask_showdown",side_effect=hold) as draw:
            try:
                ui.update(fixture())
                job = ui.job
                self.assertTrue(entered.wait(10))
                invalid = fixture()
                invalid["input_snapshot"]["state"]["hero_to_act"] = False
                ui.update(invalid)
                self.assertIsNone(ui.job)
                self.assertIsNone(ui.rendered)
                self.assertEqual(ui.decision["actions"],[])
            finally:
                release.set()
            with self.assertRaises(CancelledError):
                job.result(timeout=3)
            self.assertEqual(draw.call_count,1)

    def test_real_full_engine_verified_without_bundle(self):
        with closing(TrainingAdvice(clock=lambda:0)) as ui:
            row = fixture()
            ui.update(row)
            data = ui.job.result(timeout=45)
            ui.update(row)
            self.assertGreaterEqual(data["samples"],400)
            self.assertEqual(ui.decision["status"],"ready")
            self.assertEqual(ui.decision["verify81"]["status"],"verified")
            self.assertEqual(ui.decision["exact_bundle"],"not_loaded")
            self.assertTrue(ui.decision["actions"])

    def test_blocking_is_immediate_and_logged_without_candidates(self):
        for dynamic in (False,True):
            row = fixture()
            state, replay = map(row["input_snapshot"].get, ("state", "replay"))
            if dynamic:
                replay.update(dynamic164=dict(status="blocked",detail="动态证据待核对"))
                reason = "dynamic_unconfirmed"
            else:
                state["squid_owners"] = [None]*9
                replay["legal_rule_profile"]["clockwise_dealt_seats"] = list(range(1,8))
                replay["squid_evidence86"] = dict(reason="nine_seats_unconfirmed")
                reason = "owners_unknown"
            with closing(TrainingAdvice()) as ui, TemporaryDirectory() as tmp:
                self.assertIn("无法比较", ui.update(row))
                self.assertIsNone(ui.job)
                self.assertEqual(ui.decision["status"],"missing_total")
                self.assertEqual(ui.decision["actions"],[])
                path = Path(tmp)/"training_advice.jsonl"
                for frame in (1,2):
                    ui.update(row)
                    ui.log_rendered(path,frame)
                entry = json.loads(path.read_bytes())
                self.assertEqual(entry["samples"],0)
                self.assertEqual(entry["baseline"]["squid86"]["reason"],reason)
                self.assertEqual(entry["actions"],[])
                self.assertIsNone(json.loads(path.with_name("profile148.jsonl").read_bytes())["usage"])

    def test_expiry_during_adoption_discards_output_and_cannot_restart(self):
        now = [0]
        entered, release = Event(), Event()
        def delayed(*a,**kw):
            entered.set()
            if not release.wait(5):
                raise TimeoutError("first update did not release the worker")
            return model()
        with closing(TrainingAdvice(clock=lambda:now[0],evaluate_tree=delayed)) as ui:
            row = fixture()
            try:
                ui.update(row)
                self.assertTrue(entered.wait(3))
                self.assertTrue(ui.pending)
                self.assertFalse(ui.job.done())
            finally:
                release.set()
            ui.job.result(timeout=3)
            def adoption(*a,**kw):
                now[0] = 8
                return dict(status="ready",source="estimate",text="bad",actions=[])
            with patch("poker_ai_pro.offline_review.training_capture.estimate",side_effect=adoption) as estimate:
                ui.update(row)
                estimate.assert_called_once()
            self.assertEqual(ui.decision["status"],"expired")
            self.assertIsNone(ui.rendered)
            self.assertIsNone(ui.job)
            self.assertIn("已过期",ui.update(row))
            self.assertIsNone(ui.job)
