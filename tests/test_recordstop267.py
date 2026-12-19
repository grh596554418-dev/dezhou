"""Exercise the desktop recording callbacks without opening Tk, a video or a database."""
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from poker_ai_pro.observation import Field, Observation
from poker_ai_pro.offline_review import continuous176, errors136, live_recording, panel
from poker_ai_pro.offline_review.stop267 import GAP_NS
from poker_ai_pro.state import TableState


class RecordStop267(TestCase):
    def setUp(self):
        self.now = 1_000_000_000
        self.callbacks = {}
        v = self.view = panel.Panel.__new__(panel.Panel)
        v.args = SimpleNamespace(demo=False, no_archive=True)
        v.desktop = v.async_vision = True
        v.failed = v.done = v.closing = v.playing = False
        v.recording = v.recording_job = v.play_callback = v.archive = None
        v.training_advice = v.g54 = v.desktop_decision = None
        v.active, v.latency = 0, []
        for name in ("root identities tracker vision play_button wait_button267 archive_status "
                     "retry_button recording_path path_box advanced90 before187 check_fast90 "
                     "clear clear_wager cancel_expiry start_archive expire write stage preview "
                     "footer latency_stream").split():
            setattr(v, name, Mock())
        v.root.after_idle.side_effect = self.schedule
        v.root.after.side_effect = lambda delay, fn: self.schedule(fn)
        v.root.after_cancel.side_effect = self.callbacks.pop
        v.tracker.dynamic164 = None
        v.tracker.apply.return_value = TableState(1, "ok", hero_to_act=True)
        v.identities.rows.return_value = (panel.SeatIdentity(),)*9
        v.update_identities = lambda obs: obs
        v.live_recommendation = Mock(return_value=None)
        v.freeze_stale92 = v.superseded90 = Mock(return_value=False)
        v.stage.winfo_height.return_value = 510
        for target, name, options in (
            (panel, "perf_counter_ns", dict(side_effect=lambda: self.now)),
            (live_recording, "LiveRecording", dict(side_effect=self.new_recording)),
            (continuous176, "Continuous", dict(side_effect=lambda path: Mock(error=None, dropped=0))),
            (panel.ImageTk, "PhotoImage", {}),
            (panel.health88, "RecordingHealth", {}),
            (panel.recover138, "pending", dict(return_value=False)),
            (panel, "panel_payload", dict(return_value={"status": {}})),
            (errors136, "collect", {}),
        ):
            context = patch.object(target, name, **options)
            context.start()
            self.addCleanup(context.stop)
        self.start()

    def schedule(self, fn):
        token = object()
        self.callbacks[token] = fn
        return token

    @staticmethod
    def new_recording(folder):
        recording = Mock(video=Path("mock")/"video.mp4", count=0)

        def save(frame, timestamp, rows):
            recording.count += 1

        recording.capture.side_effect = save
        return recording

    def start(self):
        v = self.view
        v.toggle_play()
        self.assertTrue(v.playing, v.last_notice)
        self.recording = v.recording
        v.capture_integrity = Mock()
        v.capture_integrity.accept.return_value = None
        v.wait_button267.configure.assert_called_with(text="录至本手结算", state="normal")
        self.frame()

    def tick(self):
        v = self.view
        self.callbacks.pop(v.play_callback)()
        self.assertFalse(v.failed, v.last_notice)

    def frame(self, *, banner=False, clear=False, dealer=4, room="100100"):
        v = self.view
        self.now += 200_000_000
        values = {"dealer": dealer, "identity.table_id": room, "hand.settlement_banner": banner,
                  "pot.total": 0 if clear else 156, "surface": "table"}
        for i, card in enumerate(("Jh", "2s", "Ac", "6s", "5c"), 1):
            values[f"board.{i}"] = False if clear else card
        for i in range(1, 10):
            values[f"seat.{i}.stack_candidate"] = 500 + (156 if clear and i == 1 else 0)
        obs = Observation(str(v.active), "desktop", self.now, "h5",
                          {k: Field(value, .99) for k, value in values.items()})
        capture = dict(ready_ns=self.now, snapshot_ns=self.now, polled_ns=self.now)
        item = (v.active, self.now, Mock(size=(556, 984)), "desktop", None)
        v.advanced90.return_value = (item, capture, obs)
        self.tick()

    def wait(self):
        v = self.view
        v.request_stop267()
        self.assertTrue(v.stop267.pending)
        v.wait_button267.configure.assert_called_with(text="等待本手结算", state="disabled")
        self.assertIn("等待本手结算", v.archive_status.configure.call_args.kwargs["text"])
        v.play_button.configure.assert_called_with(text="立即停止")

    def sealed(self, count):
        v = self.view
        self.assertFalse(v.playing)
        self.assertIsNone(v.recording)
        self.assertIsNone(v.stop267)
        self.assertFalse(self.callbacks)
        self.assertEqual(v.recording_session.count, count)
        self.assertEqual(self.recording.capture.call_count, count)
        self.recording.continuous176.stop.assert_called_once()
        v.start_archive.assert_called_once_with(self.recording)
        v.wait_button267.configure.assert_called_with(text="录至本手结算", state="disabled")

    def test_default_recording_continues_through_receipts(self):
        self.frame(banner=True)
        self.frame(banner=True, clear=True)
        self.frame(dealer=5)
        self.assertTrue(self.view.playing)
        self.view.start_archive.assert_not_called()
        self.view.toggle_play()
        self.sealed(4)

    def test_requested_stop_saves_collection_frame_exactly_once(self):
        self.wait()
        self.frame(banner=True)
        self.assertTrue(self.view.playing)
        self.frame(banner=True, clear=True)
        self.sealed(3)
        self.assertIn("收池", self.view.stop_reason267)
        self.assertEqual(self.recording.capture.call_args.args[1], self.now)

    def test_immediate_stop_cancels_wait_even_after_a_banner(self):
        self.wait()
        self.frame(banner=True)
        self.view.toggle_play()
        self.view.request_stop267()
        self.sealed(2)

    def test_close_during_wait_seals_once_and_keeps_archive_alive(self):
        self.wait()
        self.view.close()
        self.view.close()
        self.sealed(1)
        self.view.root.destroy.assert_not_called()

    def test_new_dealer_frame_excluded(self):
        self.wait()
        self.frame(dealer=5)
        self.sealed(1)
        self.assertIn("下一手", self.view.stop_reason267)

    def test_new_room_frame_excluded(self):
        self.wait()
        self.frame(room="200200")
        self.sealed(1)
        self.assertIn("换桌", self.view.stop_reason267)

    def test_gap_expires_without_a_new_frame(self):
        self.wait()
        self.now += GAP_NS
        self.tick()
        self.sealed(1)
        self.view.advanced90.assert_called_once()

    def test_cancelled_callback_cannot_advance_or_seal_later_recording(self):
        v = self.view
        self.wait()
        late = self.callbacks[v.play_callback]
        first = self.recording
        v.toggle_play()
        self.sealed(1)
        self.start()
        self.wait()
        current = v.play_callback
        v.advanced90.reset_mock()
        late()
        v.advanced90.assert_not_called()
        v.start_archive.assert_called_once_with(first)
        self.assertIs(v.recording, self.recording)
        self.assertIs(v.play_callback, current)
        self.assertEqual(list(self.callbacks), [current])
        self.assertTrue(v.stop267.pending)

