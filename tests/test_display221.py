"""Revalidate the live panel binding before a completed result reaches Tk."""
import json
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock

from poker_ai_pro.offline_review.training_capture import WAITING
from tests import test_latency80


class Display221(TestCase):
    def setUp(self):
        test_latency80.Latency80.setUp(self)
        self.path = self.path.with_name("training_advice.jsonl")
        v = self.v
        self.state = NS(**v.training_result["input_snapshot"]["state"])
        v.review_input = NS(frame_id=self.state.evidence), self.state, 4, (200, 100)
        v.latency_stream = Mock()

    def show(self):
        self.v.show_training_frame(4, self.path, self.expires)

    def withdrawn(self, reason):
        self.v.training_text.configure.assert_called_with(text=WAITING)
        self.assertIsNone(self.v.training_frame)
        self.assertIsNone(self.v.training_advice.rendered)
        path, row = self.v.latency_stream.submit.call_args.args
        self.assertEqual(path.name, "training_jobs221.jsonl")
        self.assertEqual((row["event"], row["reason"]), ("withdrawn", reason))
        self.assertFalse(self.path.exists())

    def test_lost_action_before_paint(self):
        self.v.refresh_profiles = lambda: setattr(self.state, "hero_to_act", False)
        self.show()
        self.withdrawn("turn_lost")

    def test_changed_hand_before_paint(self):
        self.v.refresh_profiles = lambda: setattr(self.state, "hand_id", "next")
        self.show()
        self.withdrawn("hand_changed")

    def test_corrected_profile_before_paint(self):
        v = self.v
        v._used_names216 = (self.state.evidence, {2: 12})
        row = NS(player=12)
        v.identities = Mock()
        v.identities.panel_rows216.return_value = [None, row]
        v.refresh_profiles = lambda: setattr(row, "player", 13)
        self.show()
        self.withdrawn("profile_changed")

    def test_changed_opponent_stack_before_paint(self):
        stacks = self.v.training_result["input_snapshot"]["state"]["stacks"]
        self.v.refresh_profiles = lambda: stacks.__setitem__(2, stacks[2]+5)
        self.show()
        self.withdrawn("decision_changed")

    def test_old_request_timer_cannot_withdraw_new_request(self):
        self.show()
        timer = self.v.root.after.call_args.args[1]
        self.show()
        timer()
        self.assertIsNotNone(self.v.training_frame)
        self.assertIsNotNone(self.v.training_advice.rendered)

    def test_log_failure_does_not_block_render_or_withdrawal(self):
        self.v.latency_stream.submit.side_effect = RuntimeError("closed")
        self.show()
        self.assertIsNotNone(self.v.training_advice.rendered)
        self.v.clear_training("expired")
        self.assertIn("closed", self.v.last_notice)
        self.v.training_text.configure.assert_called_with(text=WAITING)
        self.assertIsNone(self.v.training_advice.rendered)

    def test_same_inputs_reuse_one_job_and_log_withdrawal(self):
        v = self.v
        v.latency_stream = None
        v.g54.strategy = None
        v.training_advice.evaluate_tree = Mock(return_value=dict(
            actions=[dict(action="FOLD",target=0,total_ev=0,chip_ev=0)],
            profile_snapshot=None, ranges={}, history_responses={}, history_fallback="sample"))
        self.show()
        v.training_advice.job.result(timeout=3)
        self.show()
        v.clear_training("turn_lost")
        v.latency_stream.close()
        rows = [json.loads(s) for s in self.path.with_name("training_jobs221.jsonl").read_bytes().splitlines()]
        self.assertIn("shown", [r["event"] for r in rows])
        self.assertEqual(rows[-1]["reason"], "turn_lost")
        counts = rows[-1]["counts"]
        self.assertEqual((counts["started"], counts["adopted"]), (1, 1))
        self.assertGreaterEqual(counts["reused"], 1)
        self.assertIn("adopted", [e["event"] for r in rows for e in r["events"]])
