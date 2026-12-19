"""Frozen desktop input must not renew a decision or break the recording."""
from unittest import TestCase
from unittest.mock import Mock

from PIL import Image

from tests import test_reader90


def notice(seq, status, gap_seq, last_clear):
    return dict(seq=seq, last_clear_seq=last_clear,
                freeze92=dict(status=status, blocked=status in ("frozen", "recovering", "invalid"),
                              gap_seq=gap_seq, gap=seq == gap_seq))


class Panel92(TestCase):
    def setUp(self):
        gate = self.gate = test_reader90.AsyncPanel90()
        self.addCleanup(gate.doCleanups)
        gate.setUp()
        self.panel = gate.v
        self.camera = gate.fixture.camera
        self.panel.footer = Mock()
        self.panel.g54 = Mock()
        self.panel.g54_prefix = Mock()
        self.panel.training_frame = (2, "unused", 9_000_000_000)
        self.panel.training_result = object()
        self.panel.g54_input = object()
        self.panel.review_input = object()
        self.panel.training_advice = Mock()
        self.panel.training_advice.decision = {"status": "waiting"}
        self.panel.training_text = Mock()
        self.panel.update_identities = Mock(side_effect=lambda o: o)

    def complete(self):
        self.gate.reader.release.set()
        self.assertTrue(test_reader90.next_result(self.panel.advance))

    def test_freeze_clears_inflight_result_and_still_records(self):
        v = self.panel
        self.camera.latest_notice.return_value = notice(15, "frozen", 14, 14)
        v.refresh_training()
        v.training_advice.update.assert_not_called()
        v.training_advice.log_rendered.assert_not_called()
        self.assertIsNone(v.training_result)
        self.assertIsNone(v.latest)
        self.assertIsNone(v.g54_input)
        self.assertIsNone(v.review_input)
        self.assertIn("静止", v.footer.configure.call_args.kwargs["text"])
        self.complete()
        v.g54_prefix.mark_gap.assert_called_once()
        v.g54_prefix.capture.assert_not_called()
        v.tracker.invalidate.assert_called_once_with("freeze92")
        v.tracker.apply.assert_not_called()
        v.update_identities.assert_not_called()
        v.live_recommendation.assert_not_called()
        v.recording.record_decision.assert_not_called()
        v.recording.capture.assert_called_once()
        v.recording.close.assert_not_called()
        self.assertIsNone(v.latest)
        self.assertEqual(v.latency[-1]["reason"], "freeze92")
        self.assertIsNone(v.latency[-1]["live_decision"])
        self.assertTrue(v.latency[-1]["latency80"]["superseded90"])
        self.assertIn("静止", v.footer.configure.call_args.kwargs["text"])

    def test_confirmation_and_restart_do_not_reopen_old_frame(self):
        v = self.panel
        self.camera.latest_notice.return_value = notice(16, "recovering", 13, 13)
        self.assertTrue(v.superseded90({"seq": 16}))
        self.assertIn("再次更新", v.footer.configure.call_args.kwargs["text"])
        self.camera.latest_notice.return_value = notice(17, "recovered", 13, 17)
        self.assertTrue(v.superseded90({"seq": 16}))
        self.assertTrue(v.superseded90({"seq": 17, "freeze92": {"blocked": True}}))
        self.assertFalse(v.superseded90({"seq": 17, "freeze92": {"blocked": False}}))
        self.assertIsNone(v.training_frame)
        v.g54_prefix.mark_gap.assert_called_once()
        v.stop_capture()
        self.assertIsNone(v.freeze92)
        self.assertEqual(v.freeze_gap_seq, -1)

    def test_short_static_table_is_valid(self):
        v = self.panel
        self.camera.latest_notice.return_value = notice(15, "still", -1, -1)
        self.assertTrue(v.training_fresh90())
        self.assertFalse(v.superseded90({"seq": 13}))
        v.tracker.invalidate.assert_not_called()
        v.g54_prefix.mark_gap.assert_not_called()
        v.training_advice.clear.assert_not_called()
        self.assertIsNotNone(v.latest)

    def test_complete_freeze_missed_in_queue_still_breaks_old_hand(self):
        v = self.panel
        self.camera.latest_notice.return_value = notice(34, "moving", 19, 25)
        self.complete()
        v.g54_prefix.mark_gap.assert_called_once()
        self.assertIsNone(v.latest)
        v.live_recommendation.assert_not_called()
        v.tracker.apply.assert_not_called()
        self.assertFalse(v.superseded90({"seq": 34}))
        self.assertTrue(v.superseded90({"seq": 23}))
        v.g54_prefix.mark_gap.assert_called_once()
        self.camera.latest_notice.return_value = notice(47, "frozen", 45, 45)
        self.assertTrue(v.superseded90({"seq": 47}))
        self.assertEqual(v.g54_prefix.mark_gap.call_count, 2)

    def test_recording_continues_until_real_new_frame_is_processed(self):
        v = self.panel
        f = self.gate.fixture
        self.camera.latest_notice.return_value = notice(14, "frozen", 14, 14)
        self.complete()
        for seq, status in [(15, "frozen"), (16, "recovering"), (17, "recovered")]:
            signal = notice(seq, status, 14, 17 if seq == 17 else 14)
            self.camera.latest_notice.return_value = signal
            image = Image.new("RGB", (556, 984))
            self.addCleanup(image.close)
            stamp = f.stamp + (seq-13)*100_000_000
            self.camera.last_timing = dict(seq=seq, backend="mss", capture_ns=stamp, snapshot_ns=stamp+1000,
                                           ready_ns=stamp+10000, polled_ns=stamp+15000, freeze92=signal["freeze92"])
            self.camera.poll.return_value = seq, stamp, image, "desktop", "live"
            v.recording.count += 1
            v.observed_route = Mock(actions=[])
            f.clock.return_value = stamp+100_000_000
            self.assertIsNone(v.advance())
            self.complete()
            self.assertEqual(v.recording.capture.call_count, seq-13)
            if seq != 17:
                v.live_recommendation.assert_not_called()
                v.tracker.apply.assert_not_called()
                self.assertIsNone(v.latest)
        v.live_recommendation.assert_called_once()
        v.tracker.apply.assert_called_once()
        v.g54_prefix.capture.assert_called_once()
        self.assertIsNotNone(v.latest)
        self.assertEqual(v.latency[-1]["index"], 6)
