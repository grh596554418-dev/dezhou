"""Process-local stage times, independent of video timestamps or a physical display."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import perf_counter_ns
from unittest import TestCase
from unittest.mock import Mock, patch

from poker_ai_pro.offline_review import latency80, panel
from poker_ai_pro.offline_review.training_capture import TrainingAdvice, WAITING
from tests.test_unified69 import test_case as formal_case


class Latency80(TestCase):
    def setUp(self):
        self.directory=TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path=Path(self.directory.name)/"training.jsonl"
        v=self.v=panel.Panel.__new__(panel.Panel)
        v.root,v.training_text,v.header=Mock(),Mock(),Mock()
        v.g54=Mock(strategy=object(),history=None,profile_snapshot=None)
        v.formal_timer=v.training_timer=v.training_poll=v.training_frame=None
        v.training_advice=TrainingAdvice()
        self.addCleanup(v.training_advice.close)
        v.training_result=formal_case()
        self.expires=perf_counter_ns()+5_000_000_000

    def test_decomposition_is_contiguous_no_imputed_ledger(self):
        timing=latency80.stages(*(i*1_000_000 for i in (0,1,3,7,9,10,14,15)),source="decode")
        result=latency80.completed(timing,22_000_000)
        self.assertEqual(result["snapshot_to_widgets_ms"],21)
        self.assertEqual(result["capture_to_widgets_ms"],22)
        self.assertIsNone(result["ledger_ms"])
        self.assertEqual(sum(result[k+"_ms"] for k in ("capture","vision","state","analysis",
                                                        "payload","recommendation","preview","widgets")),22)
        self.assertIsNone(latency80.ms(2,1))
        self.assertIsNone(latency80.ms(None,99))

    def test_formal_injection_does_not_invent_a_capture_or_worker(self):
        self.v.show_training_frame(4,self.path,self.expires)
        report=json.loads(self.path.read_bytes())["latency80"]
        for name in ("first_capture_to_widget_ms","latest_snapshot_to_widget_ms","compute_ms","poll_ms","queue_ms"):
            self.assertIsNone(report[name])
        self.assertEqual(report["frame_phase"],"first")
        self.assertTrue(report["widget_changed"])
        self.assertGreaterEqual(report["first_request_to_widget_ms"],report["widget_ms"])

    def test_keep_first_distinct_from_refresh_and_poll(self):
        v=self.v
        start=perf_counter_ns()
        entered,release=Event(),Event()
        self.addCleanup(release.set)
        def engine(*a,**kw):
            entered.set()
            release.wait(3)
            return dict(actions=[dict(action="FOLD",target=0,total_ev=0,chip_ev=0)],
                        profile_snapshot=None,ranges={},history_responses={},history_fallback="sample")
        v.training_advice.evaluate_tree=engine
        v.g54.strategy=None
        v.show_training_frame(8,self.path,self.expires,timing=dict(capture_ns=start-50_000_000,snapshot_ns=start-40_000_000))
        self.assertTrue(entered.wait(3))
        v.refresh_training()
        v.show_training_frame(9,self.path,self.expires,timing=dict(capture_ns=start-20_000_000,snapshot_ns=start-10_000_000))
        self.assertFalse(self.path.exists())
        release.set()
        v.training_advice.job.result(timeout=3)
        v.refresh_training()
        first=json.loads(self.path.read_bytes())
        timing=first["latency80"]
        self.assertEqual((timing["first_frame"],timing["frame"],timing["frames"],timing["polls"]),(8,9,2,2))
        self.assertEqual(timing["frame_phase"],"continuation")
        self.assertAlmostEqual(timing["first_capture_to_widget_ms"]-timing["latest_capture_to_widget_ms"],30)
        self.assertAlmostEqual(timing["first_snapshot_to_widget_ms"]-timing["latest_snapshot_to_widget_ms"],30)
        self.assertEqual(timing["compute_ms"],first["worker_timing_ms"]["compute"])
        self.assertGreaterEqual(timing["poll_ms"],0)
        self.assertLessEqual(timing["picked_ns"],timing["widget_ns"])
        v.training_text.cget.return_value=first["text"]
        v.show_training_frame(10,self.path,self.expires)
        self.assertFalse(v.last_training_timing["widget_changed"])
        self.assertEqual(v.last_training_timing["poll_ms"],timing["poll_ms"])
        self.assertEqual(len(self.path.read_bytes().splitlines()),1)
        v.training_result["input_snapshot"]["state"]["hand_id"]="changed"
        v.show_training_frame(11,self.path,self.expires)
        self.assertEqual(v.last_training_timing["first_frame"],11)
        self.assertIsNone(v.last_training_timing["poll_ms"])
        self.assertFalse(v.training_advice.rendered)
        self.assertFalse(v.training_advice.decision["actions"])

    def test_expiry_during_widget_update_clears_without_logging(self):
        v=self.v
        with patch.object(panel,"perf_counter_ns",side_effect=[1,2,3,5]):
            v.show_training_frame(4,self.path,5)
        v.training_text.configure.assert_called_with(text=WAITING)
        self.assertIsNone(v.last_training_timing)
        self.assertIsNone(v.training_frame)
        self.assertIsNone(v.training_advice.rendered)
        self.assertFalse(self.path.exists())

    def test_long_playback_bounded_benchmark_complete_async_drops_visible(self):
        rows=latency80.buffer(None)
        benchmark=latency80.buffer(1000)
        for i in range(1000):
            rows.append(i)
            benchmark.append(i)
        self.assertEqual(len(rows),latency80.LIMIT)
        self.assertEqual(len(benchmark),1000)
        stream=latency80.Stream(capacity=1)
        started,release=Event(),Event()
        write=stream.write
        def delayed(path,row):
            started.set()
            release.wait(3)
            write(path,row)
        try:
            with patch.object(stream,"write",side_effect=delayed):
                stream.submit(self.path,dict(frame=1))
                self.assertTrue(started.wait(3))
                stream.submit(self.path,dict(frame=2))
                self.assertEqual(stream.dropped,1)
                self.assertEqual(len(stream.pending),1)
        finally:
            release.set()
            stream.close()
        self.assertEqual(json.loads(self.path.read_bytes())["frame"],1)
        self.assertEqual(stream.failed,0)
