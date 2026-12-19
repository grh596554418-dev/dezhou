"""No live source or log writes. Exercise the UI pipeline with ordered fake grabs."""
from dataclasses import replace
from unittest import TestCase
from unittest.mock import Mock

from PIL import Image

from poker_ai_pro.live_g54 import LivePrefix
from poker_ai_pro.observation import Field
from poker_ai_pro.offline_review import panel
from poker_ai_pro.offline_review.capture84 import DesktopCapture
from poker_ai_pro.offline_review.integrity87 import Monitor, conservation, describe
from poker_ai_pro.state import StateTracker, TableState
from tests import test_panel84
from tests.test_squid86 import view


MS = 1_000_000


def snapshot(index, ms, covered=()):
    original = view(index, covered, room=None)
    original.fields["identity.table_id"] = Field("501234", .9)
    return replace(original, frame_id=f"desktop:{index}", source_id="desktop", capture_ns=ms*MS)


class Integrity87(TestCase):
    def test_worker_maximum_includes_replaced_grabs_and_excludes_warmup(self):
        camera = DesktopCapture(lambda: (0, 0, 2, 2))
        self.addCleanup(camera.close)
        camera._stats.update(dropped=2, warmup=2, captured=2)
        for ms in (100, 200, 2200, 2300, 2400):
            camera._publish(Image.new("RGB", (2, 2)), {"capture_ns": ms*MS})
            if ms in (100, 2300, 2400):
                camera.poll()[2].close()
                timing = camera.last_timing
                self.assertEqual(timing["queue_skipped"], 2 if ms == 2300 else 0)
                expected = {100: None, 2300: 2000*MS, 2400: 100*MS}
                self.assertEqual(timing["worker_max_interval_ns"], expected[ms])

    def test_stale_drops_and_clock_errors_are_not_worker_skips(self):
        monitor = Monitor()
        state = TableState(1, "ok")
        monitor.accept({"capture_ns": 10*MS}, snapshot(0, 10), state)
        monitor.reject({"queue_skipped": 3})
        monitor.reject({"queue_skipped": 2}, clock_error="采集时间倒序")
        report = monitor.accept({"capture_ns": 900*MS, "queue_skipped": 1}, snapshot(1, 900), state)
        self.assertEqual((report["queue_skipped"], report["stale_skipped"]), (6, 1))
        self.assertEqual(report["gap_reason"], "采集时间倒序")
        self.assertFalse(report["gap"])
        self.assertFalse(report["worker_gap"])
        fresh = monitor.accept({"capture_ns": 910*MS}, snapshot(2, 910), state)
        self.assertIsNone(fresh["gap_reason"])
        self.assertEqual((fresh["queue_skipped"], fresh["stale_skipped"]), (0, 0))
        self.assertEqual(report["counts"]["frames"], 2)
        self.assertEqual(fresh["counts"]["frames"], 3)

    def test_visible_money_missing_recovered_conflict_and_invalid(self):
        obs = snapshot(1, 10)
        state = TableState(1, "amount_unconfirmed", evidence=obs.frame_id)
        self.assertEqual(conservation(obs, state)["status"], "balanced")
        obs.fields["seat.9.bet"] = Field()
        self.assertEqual(conservation(obs, state)["status"], "unknown")
        self.assertIn("seat.9.bet", conservation(obs, state)["missing"])
        wagers = (0,)*7+(6, 3)
        accepted = replace(state, status="ok", contributions=wagers, pot=36)
        recovered = conservation(obs, accepted)
        self.assertEqual((recovered["basis"], recovered["difference"]), ("reconciled_state", 0))
        self.assertIsNone(recovered["visible_wagers"][8])
        self.assertEqual(conservation(obs, replace(accepted, evidence="other"))["status"], "unknown")
        for amount in (2, 9, False, -3, 3.):
            obs.fields["seat.9.bet"] = Field(amount, .95)
            self.assertEqual(conservation(obs, accepted)["status"], "conflict")
        obs.fields["seat.9.bet"] = Field(3, .95)
        obs.fields["pot.total"] = Field(39, .95)
        self.assertEqual(conservation(obs, state)["difference"], 3)


class Panel87(TestCase):
    def setUp(self):
        fixture = self.fixture = test_panel84.Panel84()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        v = self.v = fixture.v
        v.tracker = StateTracker(require_table_id=False, game="classic-squid", ante=3)
        v.g54, v.g54_prefix = Mock(), LivePrefix()
        v.clear_training = Mock()
        v.identities.room, v.identities.room_changed, v.identities.changed_seats = None, False, set()
        v.identities.playback_snapshot, v.identities.rescan_seats = True, set()
        del v.update_identities
        panel.panel_payload.side_effect = lambda *args: {"status": {}}

    def push(self, index, ms, maximum=100, skipped=0, covered=(), invalid=False):
        fixture, v = self.fixture, self.v
        fixture.stamp = ms*MS
        fixture.clock.return_value = (ms+300)*MS
        image = Image.new("RGB", (32, 32))
        self.addCleanup(image.close)
        fixture.camera.poll.return_value = index, fixture.stamp, image, "desktop", "live"
        fixture.camera.last_timing = dict(backend="mss", capture_ns=ms*MS, snapshot_ns=(ms+1)*MS,
                                          ready_ns=(ms+2)*MS, polled_ns=(ms+3)*MS)
        v.recording.count = index
        fixture.camera.last_timing.update(seq=10*index, worker_max_interval_ns=maximum*MS,
                                          queue_skipped=skipped)
        obs = snapshot(index, ms, covered)
        if invalid:
            obs.fields["pot.total"] = Field(38, .9)
        v.vision.read.return_value = obs
        self.assertTrue(v.advance())
        report = v.latency[-1]["latency80"]["integrity87"]
        self.assertEqual(v.latest["ledger"]["integrity87"], report)
        self.assertEqual(v.latency_stream.submit.call_args.args[1]["latency80"]["integrity87"], report)
        return report

    def test_queue_skips_and_real_capture_gap_are_distinct(self):
        self.push(1, 1000)
        self.push(2, 1500)
        regular = self.push(3, 2200, skipped=6)
        self.assertFalse(regular["gap"] or regular["worker_gap"])
        self.assertIsNone(regular["blocked_reason"])
        gap = self.push(4, 4200, skipped=19)
        self.assertTrue(gap["gap"])
        self.assertFalse(gap["worker_gap"])
        self.assertIn("2000", gap["blocked_reason"])
        self.assertIn("队列跳过 19", describe(gap))
        self.assertIn("本手暂停补录", panel.display_text("ledger", self.v.latest))
        later = self.push(5, 6400, maximum=2200, skipped=0)
        self.assertTrue(later["worker_gap"] and later["gap"])
        self.assertEqual(later["counts"]["worker_gaps"], 1)
        self.assertEqual(later["counts"]["gaps"], 2)
        self.assertIn("一致 5", self.v.capture_integrity.summary())

    def test_new_session_has_no_synthetic_gap(self):
        self.push(1, 1000)
        self.push(2, 1400)
        self.v.stop_capture()
        self.v.tracker.invalidate("new_capture")
        self.v.g54_prefix = LivePrefix()
        self.v.capture_last_ns = None
        current = self.push(3, 80_000)
        self.assertIsNone(current["interval_ns"])
        self.assertEqual(current["counts"]["gaps"], 0)

    def test_current_conflict_blocks_current_hand(self):
        self.push(1, 1000)
        self.push(2, 1500)
        bad = self.push(3, 2000, invalid=True)
        self.assertEqual(bad["pot"]["status"], "conflict")
        self.assertEqual(bad["pot"]["difference"], 2)
        self.assertIn("底池", bad["blocked_reason"])
        self.assertTrue(self.push(4, 2500)["blocked_reason"])

    def test_identity_hint_reaches_badge_guard_but_not_table_id_or_ledger(self):
        self.push(1, 1000)
        self.push(2, 1400)
        self.push(3, 1800, covered=(1, 2))
        v = self.v
        self.assertEqual(v.tracker.squid_evidence86["reason"], "same_hand_direct")
        self.assertIsNone(v.tracker.state.table_id)
        self.assertNotIn("identity.table_id", v.review_input[0].fields)
        self.assertNotIn("identity.table_id", v.live_recommendation.call_args.args[1].fields)
        self.assertEqual(v.identities.update.call_args.args[0].fields["table_id"].value, "501234")

