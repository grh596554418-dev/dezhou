from concurrent.futures import CancelledError
from contextlib import closing
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from poker_ai_pro.adaptive97 import Schedule
from poker_ai_pro.advice184 import run248, checkpoint
from poker_ai_pro.offline_review.training_capture import TrainingAdvice
from poker_ai_pro.sampling76 import Grouped
from tests.test_adaptive97 import simulate
from tests.test_advice184 import fixture, model


class TimeBudget248(TestCase):
    def test_only_complete_regular_endpoint_can_skip_optional_precision(self):
        ordinary = simulate(.315)
        with patch("poker_ai_pro.advice184.monotonic",return_value=6.0):
            limited = run248(8.,simulate,.315)
            self.assertEqual(simulate(.315),ordinary)
        self.assertEqual(limited["samples"],1200)
        self.assertEqual(limited["reason"],"time_budget248")
        self.assertTrue(limited["overlap"])
        self.assertIsNone(limited["trace"][-1]["next_samples"])
        self.assertEqual(limited["grid"],ordinary["grid"])
        self.assertEqual(limited["alpha_per_pair_look"],ordinary["alpha_per_pair_look"])
        with patch("poker_ai_pro.advice184.monotonic",return_value=3.):
            self.assertEqual(run248(8.,simulate,.315),ordinary)

    def test_mandatory_high_exposure_review_survives_forecast(self):
        choices = [("FOLD",0),("CALL",10)]
        risk = SimpleNamespace(cap=2400,audit={},check=lambda *_:True)
        plan = Schedule(choices,risk=risk)
        grouped = Grouped(choices)
        totals = {choice:[0.,0.] for choice in choices}
        with patch("poker_ai_pro.advice184.monotonic",return_value=7.2):
            while plan.next and plan.next<=1200:
                while grouped.draws<plan.next:
                    grouped.add((0.,0.))
                run248(8.,plan.inspect,grouped,totals)
        self.assertEqual(plan.next,2400)

    def test_hard_deadline_includes_queue_and_final_review(self):
        for timestamps in ((8.,),(7.9,8.)):
            with patch("poker_ai_pro.advice184.monotonic",side_effect=timestamps):
                with self.assertRaises(CancelledError):
                    run248(8.,lambda:"late")
        checkpoint()

    def test_preparation_cannot_renew_budget(self):
        now = [0.]
        with closing(TrainingAdvice(clock=lambda:now[0],evaluate_tree=lambda *a,**k:model())) as ui:
            inputs = ui._inputs221
            def slow(*args):
                now[0]=8.
                return inputs(*args)
            with patch.object(ui,"_inputs221",side_effect=slow):
                ui.update(fixture())
            self.assertEqual(ui.decision["status"],"expired")
            self.assertIsNone(ui.job)
