import json
from pathlib import Path
from time import sleep
from unittest import TestCase

from poker_ai_pro.offline_review.training_capture import MISSING, TrainingAdvice


class TrainingCaptureTest(TestCase):
    def test_recording_ready_turn_renders_and_invalidates(self):
        record = json.loads(Path(__file__).with_name("offline_solver_fixture.json").read_bytes())["preflop"]
        record["ledger_status"] = "READY"
        ticks = [10]
        advice = TrainingAdvice(clock=lambda: ticks[0])
        try:
            advice.update(record)
            advice.job.result(timeout=8)
            self.assertIn("EV", advice.update(record))
            ticks[0] += 8
            self.assertNotIn("EV", advice.update(record))
            advice.clear()
            self.assertEqual(advice.update(None), MISSING)
            record["input_snapshot"]["state"]["hero_to_act"] = False
            self.assertNotIn("EV", advice.update(record))
        finally:
            advice.close()
