"""Frame-level timing tests with a deterministic perf_counter_ns timeline."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from poker_ai_pro.offline_review import latency80
from poker_ai_pro.offline_review.timing88 import CaptureTimings, WINDOW


MS = 1_000_000


def phases(start, elapsed=50, *, queued=0, stale=0):
    t = start * MS
    stamps = (t + ms*MS for ms in (0, 5, 19, 23, 30, 32, 34, 40))
    row = latency80.stages(*stamps, source="capture")
    row.update(snapshot_ns=t+2*MS, capture_ms=2., normalize_ms=3., capture_queue_ms=4., vision_ms=10.,
               capture84=dict(capture_ns=t, snapshot_ns=t+2*MS, ready_ns=t+5*MS, polled_ns=t+9*MS,
                              queue_skipped=queued),
               integrity87=dict(capture_ns=t, queue_skipped=queued, stale_skipped=stale))
    return latency80.completed(row, t+elapsed*MS)


class Timing88(TestCase):
    def test_real_stages_no_advice_or_playback_times(self):
        timings = CaptureTimings()
        for other in ("demo", "decode"):
            timings.record(dict(phases(0), source=other))
        self.assertEqual(timings.snapshot()["latest"], "empty")
        self.assertIn("暂无", timings.summary())
        first = phases(0)
        timings.record(first)
        first["vision_ms"] = 1000
        metrics = timings.snapshot()["metrics"]
        self.assertIsNone(metrics["interval_ms"]["p50_ms"])
        for key, number in (("capture_ms", 2), ("normalize_ms", 3), ("capture_queue_ms", 4),
                            ("vision_ms", 10), ("widgets_ms", 10), ("capture_to_widgets_ms", 50)):
            self.assertEqual(metrics[key]["p50_ms"], number)
        self.assertNotIn("advice", timings.snapshot())
        self.assertEqual(timings.snapshot()["endpoint"], "frame_widgets_idle")

    def test_window_does_not_erase_earlier_timeouts_or_gaps(self):
        timings = CaptureTimings()
        timings.record(phases(0, 2000, queued=2, stale=1))
        timings.record(phases(2100, 2500), timed_out=True)
        timings.record(phases(5000, 1800), timed_out=True)
        initial = timings.snapshot()
        self.assertEqual(initial["totals"]["timed_out"], 3)
        self.assertEqual(initial["metrics"]["capture_to_widgets_ms"]["n"], 0)
        self.assertEqual(initial["metrics"]["processing_ms"]["max_ms"], 2500)
        self.assertEqual(initial["latest"], "timed_out")
        self.assertIn("超时清屏", timings.summary())
        for i in range(1000):
            timings.record(phases(7000+i*100, 50))
        q = timings.snapshot()
        self.assertEqual(len(timings.rows), WINDOW)
        self.assertEqual(q["window"]["displayed"], WINDOW)
        self.assertEqual(q["window"]["timed_out"], 0)
        self.assertEqual((q["totals"]["frames"], q["totals"]["timed_out"], q["totals"]["gaps"]),
                         (1003, 3, 3))
        self.assertEqual(q["totals"]["queue_skipped"], 2)
        self.assertEqual(q["metrics"]["interval_ms"]["p95_ms"], 100)
        self.assertFalse(any("capture84" in item or "integrity87" in item for item in timings.rows))

    def test_quantile_and_widget_completion_exclude_timed_out_cleanup(self):
        timings = CaptureTimings(window=20)
        for i in range(20):
            timings.record(phases(200*i, 50+i))
        metric = timings.snapshot()["metrics"]["capture_to_widgets_ms"]
        self.assertEqual(metric, dict(n=20, p50_ms=59.5, p95_ms=68, max_ms=69))
        timings.record(phases(4000, 2100))
        q = timings.snapshot()
        self.assertEqual(q["metrics"]["capture_to_widgets_ms"]["n"], 19)
        self.assertEqual(q["metrics"]["processing_ms"]["n"], 20)
        self.assertEqual(q["totals"]["timed_out"], 1)

    def test_final_rejected_polls_and_queue_skips_counted_once(self):
        timings = CaptureTimings()
        sample = phases(0, queued=4, stale=1)
        sample["capture84"]["queue_skipped"] = 1
        sample["integrity87"].update(worker_max_interval_ns=2010*MS, worker_gap=True,
                                     counts=dict(queue_skipped=4, clock_errors=2))
        timings.record(sample)
        q = timings.snapshot()
        self.assertEqual(q["totals"]["queue_skipped"], 4)
        self.assertEqual(q["totals"]["clock_errors"], 2)
        self.assertEqual(q["totals"]["worker_gaps"], 1)
        self.assertEqual(q["metrics"]["worker_max_interval_ms"]["p95_ms"], 2010)
        self.assertEqual(q["latest"], "clock_error")
        timings.record(phases(110))
        tail = dict(queue_skipped=7, stale=3, clock_errors=2)
        q = timings.snapshot(tail)
        self.assertEqual(q["latest"], "stale_before_vision")
        self.assertEqual(q["totals"]["queue_skipped"], 7)
        self.assertEqual(q["totals"]["stale"], 3)
        self.assertEqual(q["window"]["stale"], 1)
        self.assertEqual(timings.snapshot(tail), q)
        self.assertEqual(timings.snapshot()["latest"], "displayed")

    def test_bad_clock_or_bad_phase_does_not_create_success_or_poison_following_frame(self):
        for change in (dict(vision_ms=float("nan")), dict(snapshot_ns=-1), dict(endpoint="advice"),
                       dict(clock="media"), dict(capture84=dict(ready_ns=10**10)), dict(widgets_ns=0)):
            timings = CaptureTimings()
            timings.record(phases(0))
            timings.record(dict(phases(100), **change))
            self.assertEqual(timings.snapshot()["latest"], "invalid")
            next_frame = phases(200)
            next_frame["integrity87"]["interval_ns"] = 100*MS
            timings.record(next_frame)
            q = timings.snapshot()
            self.assertEqual(q["totals"]["displayed"], 2)
            self.assertEqual(q["totals"]["invalid"], 1)
            self.assertEqual(q["latest"], "displayed")
            json.dumps(q, allow_nan=False)
        for args in (dict(window=0), dict(window=True), dict(timeout_ns=-1)):
            with self.assertRaises(ValueError):
                CaptureTimings(**args)

    def test_one_saved_snapshot_is_readable_and_failed_write_preserves_it(self):
        timings = CaptureTimings()
        sample = phases(100)
        before = deepcopy(sample)
        timings.record(sample)
        self.assertEqual(sample, before)
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            advice = dict(displayed=4)
            self.assertIsNone(timings.save(directory, dict(stale=2), advice))
            file = directory/"timing88.json"
            prior = file.read_bytes()
            self.assertEqual(json.loads(prior), dict(version=88, frames=timings.snapshot(dict(stale=2)),
                                                     advice=advice))
            with patch.object(Path, "replace", side_effect=OSError("simulated failure")):
                self.assertIn("保存失败", timings.save(directory))
            self.assertIn("保存失败", timings.save(directory, advice=dict(invalid=float("nan"))))
            self.assertEqual(prior, file.read_bytes())
            self.assertEqual(list(directory.iterdir()), [file])
