"""Deterministic widget and decision lifetimes, without a physical display."""
from copy import deepcopy
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock, patch

from coverage73 import classic
from poker_ai_pro.base73 import run
from poker_ai_pro.g54.p1_engine import _fingerprint
from poker_ai_pro.offline_review import panel
from poker_ai_pro.offline_review.training_capture import WAITING
from tests import test_latency80
from tests.test_theory_ui81 import matched


class Boundaries222(TestCase):
    def setUp(self):
        test_latency80.Latency80.setUp(self)
        self.origin = self.now = 10_000_000_000
        timer = patch.object(panel, "perf_counter_ns", side_effect=lambda: self.now)
        timer.start()
        self.addCleanup(timer.stop)
        v = self.v
        v.training_advice.clock = lambda: (self.now-self.origin)/1e9
        v.training_result = matched()
        v.latency_stream = Mock()
        v.advice_grade212 = Mock()
        for widget in (v.training_text, v.advice_grade212):
            state = dict(text=WAITING)
            widget.cget.side_effect = state.get
            widget.configure.side_effect = state.update
            widget.winfo_ismapped.return_value = 1
            widget.winfo_viewable.return_value = 1
        v.root.winfo_ismapped.return_value = v.root.winfo_viewable.return_value = 1

    def frame(self, i):
        v = self.v
        state = NS(**v.training_result["input_snapshot"]["state"])
        v.review_input = NS(frame_id=state.evidence), state, i, (200, 100)
        captured = self.now-5_000_000
        v.show_training_frame(i, self.path, captured+panel.FRESH_NS,
                              timing=dict(capture_ns=captured, snapshot_ns=captured+1_000_000))

    def test_new_evidence_hash_cannot_extend_the_same_verified_action(self):
        v = self.v
        self.frame(1)
        end = v.training_frame[2]
        for i in (2, 3):
            self.now += 200_000_000
            q = matched()
            snap = q["input_snapshot"]
            snap["replay"]["frame"] = i
            snap["state"]["evidence"] = f"capture-{i}"
            digest = _fingerprint(snap)
            q["input_snapshot_hash"] = q["final_decision"]["evidence"]["input_snapshot_hash"] = digest
            v.training_result = q
            self.frame(i)
            self.assertEqual(v.training_advice.decision["evidence"]["input_snapshot_hash"], digest)
            self.assertEqual(v.training_frame[2], end)
        v.training_result["final_decision"]["evidence"]["input_snapshot_hash"] = "b"*64
        self.frame(4)
        self.assertFalse(v.training_advice.decision["actions"])
        self.assertNotIn("跟注到 30", v.training_text.cget("text"))

    def test_stable_does_not_repaint_or_extend_first_capture(self):
        v = self.v
        self.frame(1)
        self.assertIn("精确策略已匹配", v.training_text.cget("text"))
        first = deepcopy(v.last_display222)
        self.assertEqual(first["first_ready_ms"], 5)
        deadline = self.origin-5_000_000+panel.FRESH_NS
        for i in range(2, 52):
            self.now += 150_000_000
            self.frame(i)
            self.assertEqual(v.training_frame[2], deadline)
            for key in ("window","first_frame","first_capture_ns","first_ready_ns","first_ready_ms"):
                self.assertEqual(v.last_display222[key], first[key])
            self.assertEqual(v.last_display222["event"], "retained")
        v.training_text.configure.assert_called_once()
        v.advice_grade212.configure.assert_called_once()
        self.now = deadline
        self.frame(52)
        self.assertEqual(v.training_text.cget("text"), WAITING)
        self.assertFalse(v.training_advice.decision["actions"])
        self.assertEqual(v.last_display222["event"], "expired")
        self.now += 200_000_000
        v.training_result = matched()
        self.frame(53)
        self.assertFalse(v.training_advice.decision["actions"])
        self.assertNotIn("跟注到 30", v.training_text.cget("text"))
        self.assertEqual(v.last_display222["window"], first["window"])
        self.assertEqual(v.last_display222["first_capture_ns"], first["first_capture_ns"])
        v.clear_training("turn_lost")
        self.now += 100_000_000
        v.training_result = matched()
        self.frame(54)
        self.assertIn("跟注到 30", v.training_text.cget("text"))
        self.assertNotEqual(v.last_display222["window"], first["window"])
        self.assertEqual(v.last_display222["first_frame"], 54)

    def test_turn_lost_withdraws_before_next_timer(self):
        v = self.v
        self.frame(1)
        self.assertTrue(v.training_advice.decision["actions"])
        v.review_input[1].hero_to_act = False
        v.refresh_training()
        self.assertEqual(v.training_text.cget("text"), WAITING)
        self.assertFalse(v.training_advice.decision["actions"])
        self.assertIsNone(v.training_timer)
        self.assertEqual(v.last_display222["reason"], "turn_lost")

    def test_timer_expiry_cannot_restart_the_same_decision(self):
        v = self.v
        self.frame(1)
        self.now = v.training_frame[2]
        expire = v.root.after.call_args.args[1]
        expire()
        self.assertFalse(v.training_advice.decision["actions"])
        self.assertEqual(v.training_text.cget("text"), WAITING)
        v.training_result = matched()
        self.now += 100_000_000
        self.frame(2)
        self.assertFalse(v.training_advice.decision["actions"])
        self.assertNotIn("跟注到 30", v.training_text.cget("text"))

    def test_hidden_widgets_do_not_claim_visible_time(self):
        v = self.v
        v.training_text.winfo_ismapped.return_value = 0
        v.training_text.winfo_viewable.return_value = 0
        self.frame(1)
        self.assertIsNone(v.last_display222["first_ready_ms"])
        v.training_text.winfo_ismapped.return_value = 1
        v.training_text.winfo_viewable.return_value = 1
        self.now += 100_000_000
        self.frame(2)
        self.assertEqual(v.last_display222["first_ready_ms"], 105)

    def test_reused_verified_matrix_still_rejects_tampering(self):
        row = classic("flop", 2)
        data = run(row, refine=False, samples=18, seed=19)
        row["ledger_status"] = "READY"
        advice = self.v.training_advice
        advice.evaluate_tree = Mock(return_value=data)
        advice.update(row)
        result = advice.job.result(timeout=5)
        advice.update(row)
        self.assertEqual(advice.decision["verify81"]["status"], "verified")
        self.assertTrue(advice.decision["actions"])
        deadline = advice.deadline
        for i in range(1, 8):
            self.now += 1_000_000_000
            advice.update(row)
            self.assertEqual(advice.deadline, deadline)
        self.assertGreaterEqual(advice.reused222, 7)
        advice.evaluate_tree.assert_called_once()
        result["baseline"]["solution"]["dual"][0] = float("nan")
        advice.update(row)
        self.assertFalse(advice.decision["actions"])
        self.assertEqual(advice.decision["status"], "verification_failed")
