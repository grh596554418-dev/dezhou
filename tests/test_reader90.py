"""Threaded full reads, ordered frame ownership and withdrawal on new evidence."""
from threading import Event, get_ident
from time import perf_counter, sleep
from unittest import TestCase
from unittest.mock import Mock, patch

from PIL import Image

from poker_ai_pro.calibration import H5_831, H5_ENCODED_SIZE
from poker_ai_pro.observation import Observation, Field
from poker_ai_pro.offline_review.reader90 import Reader90
from poker_ai_pro.replay_cues import ReplayVision, normalized
from tests import test_panel84


class GateReader:
    def __init__(self):
        self.entered, self.release = Event(), Event()
        self.threads = []
        self.error = None

    def read(self, image, frame_id, source, capture_ns):
        self.threads.append(get_ident())
        self.entered.set()
        if not self.release.wait(3):
            raise RuntimeError("test timed out")
        if self.error:
            raise self.error
        image.getpixel((0, 0))
        return Observation(frame_id, source, capture_ns, "h5", {"surface": Field("table", .9)})


def next_result(poll):
    until = perf_counter() + 4
    while perf_counter() < until:
        result = poll()
        if result is not None:
            return result
        sleep(.002)
    raise AssertionError("recognition timed out")


class Worker90(TestCase):
    def item(self, n):
        image = Image.new("RGB", (8, 9))
        self.addCleanup(image.close)
        return n, n*1000, image, "desktop", "live"

    def gate(self):
        reader = GateReader()
        worker = Reader90(reader).start()
        self.addCleanup(worker.wait_closed, 2)
        self.addCleanup(reader.release.set)
        self.addCleanup(worker.close)
        return reader, worker

    def test_nonblocking_close_discards_running_and_rejected_frames(self):
        reader, worker = self.gate()
        a, b = self.item(1), self.item(2)
        worker.submit(a, {"capture_ns": a[1]})
        self.assertTrue(reader.entered.wait(2))
        self.assertTrue(worker.busy)
        self.assertIsNone(worker.poll())
        with self.assertRaises(RuntimeError):
            worker.submit(b, {"capture_ns": b[1]})
        with self.assertRaises(ValueError):
            b[2].getpixel((0, 0))
        worker.close()
        self.assertFalse(worker.wait_closed(.005))
        reader.release.set()
        self.assertTrue(worker.wait_closed(2))
        self.assertIsNone(worker.poll())
        with self.assertRaises(ValueError):
            a[2].getpixel((0, 0))

    def test_error_does_not_return_pixels_or_cross_sessions(self):
        failed = GateReader()
        failed.error = ValueError("failed")
        failed.release.set()
        worker = Reader90(failed).start()
        self.addCleanup(worker.close)
        item = self.item(1)
        worker.submit(item, {"capture_ns": item[1]})
        with self.assertRaisesRegex(RuntimeError, "failed"):
            next_result(worker.poll)
        with self.assertRaises(ValueError):
            item[2].getpixel((0, 0))

    def test_production_reader_reuses_immutable_canonical_canvas(self):
        reader = ReplayVision(H5_831, None, None, (0, 0, *H5_ENCODED_SIZE), read_table_id=False)
        reader.ocr_available = False
        worker = Reader90(reader).start()
        self.addCleanup(worker.wait_closed, 2)
        self.addCleanup(worker.close)
        image = Image.new("RGB", H5_ENCODED_SIZE, (35, 145, 117))
        self.addCleanup(image.close)
        canvas = normalized(image)
        canvas.setflags(write=False)
        expected = reader.read(image, "desktop:3", "desktop", 123)
        with patch("poker_ai_pro.vision.normalized", side_effect=AssertionError):
            worker.submit((3, 123, image, "desktop", "live"), {"capture_ns": 123}, canvas)
            item, timing, obs = next_result(worker.poll)
        self.assertEqual(obs, expected)
        self.assertIs(item[2], image)
        self.assertLessEqual(timing["submitted_ns"], timing["reader_start_ns"])
        self.assertLessEqual(timing["reader_done_ns"], timing["reader_polled_ns"])
        self.assertFalse(worker.busy)


class AsyncPanel90(TestCase):
    def setUp(self):
        f = self.fixture = test_panel84.Panel84()
        self.addCleanup(f.doCleanups)
        f.setUp()
        v = self.v = f.v
        v.async_vision = True
        v.reader90 = None
        v.fast_clear_seq = -1
        v.review_input = v.g54_input = v.training_frame = None
        v.training_timer = v.training_poll = v.formal_timer = None
        v.write = Mock()
        del v.clear
        f.frame()
        self.reader = GateReader()
        v.vision = self.reader
        self.addCleanup(v.stop_capture)
        self.addCleanup(self.reader.release.set)
        f.camera.latest_notice.return_value = {"seq": 13, "last_clear_seq": -1}
        f.camera.take_canonical.return_value = None
        self.assertIsNone(v.advance())
        self.assertTrue(self.reader.entered.wait(1))
        self.assertNotEqual(self.reader.threads, [get_ident()])
        self.assertTrue(f.factory.call_args.kwargs["fast_scan"])

    def test_newer_change_clears_even_if_followed_by_unchanged_frame(self):
        f, v = self.fixture, self.v
        f.camera.latest_notice.return_value = {"seq": 16, "last_clear_seq": 15, "clear": False}
        self.assertIsNone(v.advance())
        self.assertIsNone(v.latest)
        self.assertEqual(f.camera.poll.call_count, 1)
        self.reader.release.set()
        self.assertTrue(next_result(v.advance))
        v.recording.capture.assert_called_once()
        v.live_recommendation.assert_not_called()
        self.assertIsNone(v.latest)
        self.assertTrue(v.latency[-1]["latency80"]["superseded90"])
        self.assertFalse(any("frame" in c.args[0].get("status", {}) for c in v.write.call_args_list))

    def test_pixels_only_do_not_prevent_legitimate_refresh(self):
        f, v = self.fixture, self.v
        f.camera.latest_notice.return_value = {"seq": 14, "last_clear_seq": -1, "refresh": True}
        self.assertIsNone(v.advance())
        self.reader.release.set()
        self.assertTrue(next_result(v.advance))
        v.live_recommendation.assert_called_once()
        self.assertFalse(v.latency[-1]["latency80"]["superseded90"])
        self.assertIsNotNone(v.latest)

    def test_pause_discards_pending_ocr_and_never_reuses_output(self):
        v = self.v
        worker = v.reader90
        v.stop_capture()
        self.assertIsNone(v.reader90)
        self.reader.release.set()
        self.assertTrue(worker.wait_closed(2))
        self.assertIsNone(worker.poll())
        v.recording.capture.assert_not_called()
        v.live_recommendation.assert_not_called()

