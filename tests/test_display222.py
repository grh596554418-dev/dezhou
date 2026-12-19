"""Capture-to-idle timing is independent of job identity and widget visibility."""
import json
import os
from time import perf_counter_ns
from types import SimpleNamespace as NS
from unittest import TestCase, skipUnless
from unittest.mock import patch

from poker_ai_pro.offline_review import display222, grade212
from poker_ai_pro.offline_review.training_capture import WAITING
from tests import test_latency80, test_grade212


class Display222(TestCase):
    def setUp(self):
        test_latency80.Latency80.setUp(self)
        self.origin = perf_counter_ns()-100_000_000
        self.v.training_text.winfo_ismapped.return_value = 1
        self.v.training_text.winfo_viewable.return_value = 1

    def show(self, index, decision=None):
        v = self.v
        def update(*args, **kwargs):
            v.training_advice.key = str(index)
            v.training_advice.decision = decision or test_grade212.robust()
            return "test"
        with patch.object(v.training_advice, "update", side_effect=update), \
                patch.object(v.training_advice, "log_rendered"):
            v.show_training_frame(index, self.path, self.expires,
                                  timing=dict(capture_ns=self.origin+index*1_000_000))
        return v.last_training_timing["display222"]

    def test_hint_and_key_change_keep_first_capture_and_first_grade(self):
        hint = dict(status="hint",source="simulation",kind="conditional",
                    actions=[],scenario211=dict(cases=[{"label":"case1"}]))
        first = self.show(0, hint)
        self.assertIsNone(first["first_ready_ns"])
        ready = self.show(1)
        self.assertEqual((ready["first_frame"], ready["first_grade"]), (0, "B"))
        self.assertEqual(ready["first_ready_ms"], (ready["widget_ns"]-self.origin)/1e6)
        self.assertTrue(ready["first_ready"])
        again = self.show(2, test_grade212.simulation())
        self.assertFalse(again["first_ready"])
        self.assertEqual(again["first_ready_ns"], ready["first_ready_ns"])
        self.assertEqual((again["first_grade"], again["grade"]), ("B", "C"))

    def test_expiry_does_not_start_new_turn(self):
        ready = self.show(0)
        self.v.clear_training("expired")
        self.assertEqual(self.v.last_display222["event"], "expired")
        self.v.training_text.configure.assert_called_with(text=WAITING)
        self.assertIsNone(self.v.training_frame)
        self.assertEqual(self.show(1)["window"], ready["window"])
        self.v.clear_training("turn_lost")
        self.assertEqual(self.v.last_display222["event"], "withdrawn")
        self.assertNotEqual(self.show(2)["window"], ready["window"])

    def test_hand_and_street_restart_timing(self):
        state = self.v.training_result["input_snapshot"]["state"]
        self.show(0)
        state["street"] = "flop"
        self.assertEqual(self.show(1)["first_frame"], 1)
        state["hand_id"] = "new"
        self.assertEqual(self.show(2)["first_frame"], 2)

    def test_raw_controls_begin_before_state_confirmation(self):
        v = self.v
        obs = NS(fields={"hero.to_act": NS(value=True)}, frame_id="opening")
        state = NS(evidence="previous", hero_to_act=None)
        self.assertTrue(display222.raw_turn(v, obs, state, 0, self.path, dict(capture_ns=self.origin)))
        v.clear_training("not_ready")
        self.assertEqual(v.last_display222["event"], "waiting")
        v.training_text.configure.assert_called_with(text=WAITING)
        ready = self.show(4)
        self.assertEqual((ready["first_frame"], ready["first_capture_ns"]), (0, self.origin))
        self.assertGreaterEqual(ready["first_ready_ms"], 100)

    def test_fresh_formal_proof_does_not_extend_same_action(self):
        turn = display222.Turn(1, "hand", "river", 3, self.path, {})
        def key(proof):
            return (("formal", (True, (("evidence", proof), ("text", "same")))),)
        self.assertEqual(turn.deadline(key(1), 100), 100)
        self.assertEqual(turn.deadline(key(2), 200), 100)

    def test_no_invented_capture_or_visibility(self):
        v = self.v
        v.training_text.winfo_viewable.return_value = None
        self.assertEqual(self.show(0)["visibility"], "unknown")
        self.assertIsNone(v.last_display222["first_ready_ns"])
        v.clear_training("turn_lost")
        v.training_text.winfo_viewable.return_value = 1
        display222.begin(v, 1, self.path, None)
        self.assertIsNone(self.show(2)["first_ready_ms"])

    def test_write_rows_no_private_inputs(self):
        self.path = self.path.with_name("training_advice.jsonl")
        self.show(0)
        self.v.clear_training("turn_lost")
        self.v.latency_stream.close()
        rows = [json.loads(s) for s in self.path.with_name("training_display222.jsonl").read_bytes().splitlines()]
        self.assertEqual([r["event"] for r in rows], ["ready", "withdrawn"])
        self.assertNotIn("hand_id", rows[0])

    @skipUnless(os.environ.get("POKER_TEST_TK")=="1", "requires Tk")
    def test_actual_tk_hidden_then_mapped_unchanged_text(self):
        import tkinter as tk
        root = self.v.root = tk.Tk()
        root.withdraw()
        self.addCleanup(root.destroy)
        self.v.training_text = tk.Label(root)
        self.v.training_text.pack()
        hidden = self.show(0)
        self.assertEqual(hidden["visibility"], "hidden")
        self.assertIsNone(hidden["first_ready_ms"])
        root.deiconify()
        root.update()
        mapped = self.show(1)
        self.assertEqual((mapped["visibility"], mapped["first_frame"]), ("mapped", 0))
        self.assertGreaterEqual(mapped["first_ready_ms"], 100)
        self.assertEqual(self.v.training_text.cget("text"), "test")
        self.assertEqual(mapped["first_grade"], grade212.classify(test_grade212.robust())["grade"])
        self.v.clear_training("turn_lost")
