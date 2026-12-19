"""One recording at a time. No hardware, GUI, archive or user history is opened."""
import json
from threading import get_ident
from time import perf_counter_ns
from unittest import TestCase
from unittest.mock import Mock, patch

from poker_ai_pro.offline_review import health88, latency80, panel
from tests import test_latency80, test_panel82, test_panel84


def request(ms=100):
    return dict(source="capture", clock="perf_counter_ns", capture_ns=ms*1_000_000)


READY = dict(status="ready", actions=[{"action": "CHECK"}])


class Advice88(TestCase):
    def test_rolling_count_and_only_measured_updates_enter_percentiles(self):
        stats = health88.AdviceTimings(window=3)
        for n, (status, changed, timing) in enumerate((
                ("missing", True, request()), ("verification_failed", True, request()),
                ("ready", False, request()), ("expired", True, request()),
                ("ready", True, {"request_ns": 4}), ("ready", True, request(110)),
                ("ready", True, request(120)))):
            window = latency80.Window(n, timing)
            stats.bind(window)
            stats.observe(dict(status="pending"), {})
            stats.bind(window)
            for _ in range(4):
                stats.observe(dict(READY, status=status), dict(widget_ns=180_000_000, widget_changed=changed))
        stats.clear()
        q = stats.snapshot()
        self.assertEqual(q["outcomes"], 3)
        self.assertEqual(q["totals"], dict(requested=7, displayed=3, unchanged=1, no_advice=2,
                                           invalidated=1, measured=2, unknown_origin=1, pending=0))
        self.assertEqual(q["latency_ms"], dict(n=2, median=65, p95=70, maximum=70))
        self.assertIn("缺少真实采集起点", stats.summary())

    def test_repeated_requests_and_renewal_use_the_first_capture(self):
        stats = health88.AdviceTimings()
        window = latency80.Window("first", request(25))
        stats.bind(window)
        window.observe(request(100))
        stats.bind(window)
        stats.observe(READY, dict(widget_ns=210_000_000, widget_changed=True))
        self.assertEqual(stats.snapshot()["latency_ms"]["median"], 185)
        stats.bind(latency80.Window("later", request()))
        stats.bind(latency80.Window("following", request()))
        stats.clear()
        stats.clear()
        self.assertEqual(stats.snapshot()["totals"]["invalidated"], 2)


class Controller88(TestCase):
    def fixture(self, fixture):
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        return fixture.v

    def test_real_update_no_duplicate_after_poll_or_refresh(self):
        f = test_latency80.Latency80()
        v = self.fixture(f)
        v.recording_health = health88.RecordingHealth()
        start = perf_counter_ns() - 2_000_000
        timing = dict(source="capture", clock="perf_counter_ns", capture_ns=start)
        v.show_training_frame(2, f.path, f.expires, timing=timing)
        v.refresh_training()
        v.show_training_frame(3, f.path, f.expires, timing=timing)
        v.clear_training()
        counts = v.recording_health.advice.totals
        self.assertEqual((counts["requested"], counts["displayed"], counts["measured"]), (1, 1, 1))
        self.assertGreaterEqual(v.recording_health.advice.snapshot()["latency_ms"]["median"], 2)
        v.show_training_frame(4, f.path, 0)
        self.assertEqual(counts["invalidated"], 1)

    def test_real_capture_frame_counts_original_timestamps(self):
        f = test_panel84.Panel84()
        v = self.fixture(f)
        v.recording_health = health88.RecordingHealth()
        f.frame()
        self.assertTrue(v.advance())
        q = v.recording_health.frames.snapshot()
        self.assertEqual(q["metrics"]["capture_to_widgets_ms"]["p50_ms"], 500)
        self.assertEqual(q["metrics"]["vision_ms"]["p50_ms"], 250)
        self.assertEqual(q["totals"]["displayed"], 1)
        self.assertEqual(v.recording_health.advice.totals["requested"], 0)

    def test_background_save_survives_archive_retry_and_retains_details(self):
        f = test_panel82.Panel82()
        v = self.fixture(f)
        v.args.demo = False
        v.toggle_play()
        health = v.recording_health
        health.advice.bind(latency80.Window("unfinished", request()))
        worker = []
        save = health.frames.save
        def record(*args, **kwargs):
            worker.append(get_ident())
            return save(*args, **kwargs)
        health.frames.save = record
        f.archive.side_effect = [OSError("database is locked"), f.archive.return_value]
        v.toggle_play()
        f.finish()
        self.assertTrue(health.saved)
        self.assertIs(v.recording_health, health)
        data = json.loads((f.video.parent/"timing88.json").read_bytes())
        self.assertEqual(data["advice"]["totals"]["invalidated"], 1)
        self.assertEqual(data["frames"]["totals"]["frames"], 0)
        v.retry_recording()
        f.finish()
        self.assertEqual(len(worker), 1)
        self.assertNotEqual(worker[0], get_ident())
        v.latency_stream = None
        v.recording_path.get.return_value = str(f.video)
        v.footer.cget.return_value = v.archive_status.cget.return_value = "已结束"
        with (patch.object(panel.tk, "Toplevel"), patch.object(panel.tk, "Text") as text,
              patch.object(panel.ttk, "Scrollbar")):
            v.show_recording_details()
            summary = text.return_value.insert.call_args.args[-1]
            self.assertIn("本次性能汇总", summary)
            self.assertIn("失效 1", summary)
            self.assertIn("timing88.json", summary)
        v.toggle_play()
        self.assertIsNot(v.recording_health, health)
        self.assertEqual(v.recording_health.advice.totals["requested"], 0)

    def test_save_failure_does_not_prevent_sealing_and_demo_never_writes(self):
        f = test_panel82.Panel82()
        v = self.fixture(f)
        v.toggle_play()
        v.toggle_play()
        f.finish()
        self.assertFalse((f.video.parent/"timing88.json").exists())
        v.args.demo = False
        v.toggle_play()
        v.recording_health.frames.save = Mock(side_effect=OSError("disk busy"))
        v.toggle_play()
        f.finish()
        self.assertIn("OSError", v.recording_health.error)
        self.assertTrue(v.recording_session.sealed)
        self.assertIn("耗时汇总未保存", v.archive_status.configure.call_args.kwargs["text"])

