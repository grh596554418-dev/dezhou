import json
from types import SimpleNamespace
from unittest import TestCase
from tests import test_panel84
from poker_ai_pro.offline_review import errors136


class Errors136(TestCase):
    def setUp(self):
        self.f = test_panel84.Panel84()
        self.addCleanup(self.f.doCleanups)
        self.f.setUp()

    def test_panel_recording_reference_and_privacy(self):
        f = self.f
        f.frame()
        v = f.v
        v.tracker.apply.return_value.hand_id = "sensitive-name"
        self.assertTrue(v.advance())
        path,data = next(call.args for call in v.latency_stream.submit.call_args_list
                         if call.args[0].name=="errors136.jsonl")
        self.assertEqual((path.parent,data["recorded_frame"]),(v.recording.video.parent,2))
        self.assertIn("missing_money",data["reasons"])
        self.assertNotIn("sensitive",json.dumps(data))
        self.assertNotIn("desktop",json.dumps(data))

    def test_dedup_reset_and_no_claim_before_recording(self):
        f = self.f
        f.frame()
        v = f.v
        s = v.tracker.apply.return_value
        o = v.vision.read.return_value
        v.recording.count = 0
        errors136.collect(v,o,s,None)
        v.latency_stream.submit.assert_not_called()
        v.recording.count = 1
        for _ in range(2):
            errors136.collect(v,o,s,None)
        self.assertEqual(v.latency_stream.submit.call_count,1)
        s.hero_to_act = False
        errors136.collect(v,o,s,None)
        errors136.collect(v,o,s,dict(pot=dict(status="conflict"),gap_reason="private"))
        row = v.latency_stream.submit.call_args.args[1]
        self.assertEqual(row["reasons"],["money_conflict","capture_gap"])
        self.assertNotIn("private",json.dumps(row))

    def test_demo_never_records_diagnostic(self):
        f = self.f
        f.frame()
        f.v.args.demo = True
        from unittest.mock import patch
        with patch("poker_ai_pro.offline_review.panel.demo.observation",return_value=f.v.vision.read.return_value):
            self.assertTrue(f.v.advance())
        f.v.latency_stream.submit.assert_not_called()
