"""Training, replay and logs must use the same decision text."""
from contextlib import closing
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from poker_ai_pro.base73 import run
from poker_ai_pro.offline_review.training_capture import TrainingAdvice, display
from poker_ai_pro.offline_review.unified69 import estimate, formal
from tests.test_participation86 import sample
from tests.test_squid79 import closed
from tests.test_squid_ui79 import render
from tests.test_theory_ui81 import matched


class DecisionText88(TestCase):
    def test_blocked_settlement_one_result_for_screen_replay_and_log(self):
        wrong = closed(False)
        wrong["input_snapshot"]["state"]["squid_remaining"] = 2
        for record, reason in ((sample(), "participants_unknown"), (wrong, "remaining_conflict")):
            with self.subTest(reason=reason), TemporaryDirectory() as tmp, \
                    closing(TrainingAdvice(clock=lambda:0., evaluate_tree=run)) as advice:
                text = render(advice, record)
                data = advice.rendered[0]
                original = deepcopy(data)
                decision = estimate(data, display, require_verified=True)
                audit = data["baseline"]["squid86"]
                self.assertEqual(audit["reason"], reason)
                self.assertEqual(decision["status"], "missing_total")
                self.assertEqual(decision["text"], text)
                self.assertEqual(display(data), text)
                self.assertEqual(decision["theory81"]["detail"], advice.profile_text)
                self.assertEqual(text.count(audit["detail"]), 1)
                self.assertEqual(data, original)
                for key, value in decision.items():
                    self.assertEqual(advice.decision[key], value)
                path = Path(tmp)/"result.jsonl"
                advice.log_rendered(path, 1, text)
                event = json.loads(path.read_bytes())
                self.assertEqual(event["decision"], advice.decision)
                self.assertEqual(event["text"], text)
                self.assertEqual(event["actions"], [])
                self.assertIsNone(event["metric"])

    def test_switch_to_formal_drops_previous_missing_detail(self):
        with closing(TrainingAdvice(clock=lambda:0., evaluate_tree=run)) as advice:
            render(advice, sample())
            record = matched()
            expected = formal(record, True)
            self.assertEqual(advice.update(record, formal_enabled=True), expected["text"])
            self.assertEqual(advice.decision, expected)
            self.assertEqual(advice.profile_text, expected["theory81"]["detail"])
