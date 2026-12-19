"""No desktop or poker footage needed for fast channel invariants."""
from contextlib import ExitStack
import json
from time import perf_counter_ns
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from PIL import Image

from poker_ai_pro import fast90 as fast
from poker_ai_pro.offline_review.capture84 import DesktopCapture, CaptureError
from poker_ai_pro.offline_review.timing88 import CaptureTimings


class FastChanges(TestCase):
    def setUp(self):
        patches = ExitStack()
        self.addCleanup(patches.close)

        def mock(obj, key, value):
            return patches.enter_context(patch.object(obj, key, return_value=value))

        self.layout = mock(fast.h5, "table_geometry", "compact")
        self.terminal = mock(fast, "score_template", 0.)
        mock(fast, "cue_templates", {"settlement_compact": None, "settlement_full": None})
        mock(fast.RoomBoundary, "changed", False)
        self.room = mock(fast, "room_number", ("123456", .95))
        self.labels = mock(fast, "action_labels", (None,)*9)
        self.turn = mock(fast, "compact_turn", (True, .91, ""))
        self.proposal = mock(fast, "recover_encoded_money", (36, 27, (0, 0, 0, 0, 6, 3, 0, 0, 0)))
        self.direct = mock(fast.h5, "white_number", None)
        self.scanner = fast.FastScan()
        self.frame = np.empty((*fast.REFERENCE_SIZE[::-1], 3), np.uint8)
        self.frame[:] = (100, 130, 20)

    def read(self, i, **kwargs):
        return self.scanner.read(None, i, frame=self.frame, **kwargs)

    def test_exact_pixels_only_refresh_but_changed_action_amount_or_turn_clears(self):
        self.assertEqual(self.read(1)["pot"], 36)
        self.frame[0, 0, 2] += 1
        self.assertFalse(self.read(2)["refresh"])
        x, y = fast.h5.COMPACT_WAGERS[2][:2]
        self.frame[y, x, 0] += 1
        x, y = fast.h5.COMPACT_TOTAL[:2]
        self.frame[y-3, x, 2] += 1
        x, y, _ = fast.ACTION_CENTERS["compact"][3]
        self.frame[y, x+20, 0] += 1
        q = self.read(3)
        self.assertTrue(q["refresh"])
        self.assertFalse(q["clear"])
        self.assertTrue({"pot.total", "seat.3.bet", "seat.4.action"}.issubset(q["regions"]))
        self.labels.return_value = (None, None, "call") + (None,)*6
        self.proposal.return_value = (42, 27, (0, 0, 6, 0, 6, 3, 0, 0, 0))
        q = self.read(4)
        self.assertEqual(set(q["changed"]), {"pot.total", "seat.3.action", "seat.3.bet"})
        self.assertTrue(q["clear"])
        self.assertFalse(self.read(5)["clear"])
        self.turn.return_value = (False, .91, "")
        self.assertEqual(self.read(6)["changed"], ("hero.to_act",))
        json.dumps(q, allow_nan=False)

    def test_missing_conflict_never_reuse_or_subtract_money(self):
        self.read(1)
        self.proposal.return_value = None
        q = self.read(2)
        self.assertEqual(q["status"], "missing")
        self.assertTrue(q["clear"])
        self.assertIsNone(q["pot"])
        self.assertIsNone(q["contributions"])
        x, y = fast.h5.COMPACT_TOTAL[:2]
        self.frame[y, x, 0] += 1
        self.assertFalse(self.read(3)["clear"])
        self.frame[y+1:y+11, x+4:x+7] = 240
        self.assertTrue(self.read(4)["clear"])
        self.proposal.return_value = (36, 27, (0,)*9)
        q = self.read(5)
        self.assertEqual(q["status"], "conflict")
        self.assertTrue(q["clear"])
        self.proposal.return_value = (27, 27, (0,)*9)
        self.direct.side_effect = [36, 27]
        q = self.read(6)
        self.assertEqual(q["status"], "conflict")
        self.assertIsNone(q["pot"])

    def test_unchanged_money_board_dealt_obscured_and_new_hand(self):
        self.assertEqual(self.read(1)["board_count"], 0)
        top = 408
        for t, count in enumerate((3, 4, 5, 0), 2):
            if not count:
                self.frame[:] = (100, 130, 20)
            for x in fast.h5.BOARD_X[:count]:
                self.frame[top:top+63, x:x+43] = 230
            q = self.read(t)
            self.assertEqual(q["board_count"], count)
            self.assertTrue(q["clear"])
            self.assertEqual(q["changed"], ("board.count",))
        x = fast.h5.BOARD_X[3]
        self.frame[top:top+63, x:x+43] = 230
        self.assertIsNone(self.read(6)["board_count"])
        self.frame[top:top+63, x:x+43] = 0
        self.assertIsNone(self.read(7)["board_count"])
        self.frame[top, x, 0] += 1
        self.assertFalse(self.read(8)["clear"])

    def test_boundary_invalidation_and_clock_errors(self):
        self.read(1, seq=1)
        q = self.read(2, seq=3)
        self.assertTrue(q["clear"])
        self.assertEqual(q["reason"], "capture_gap")
        self.assertEqual(self.read(3, source="new")["reason"], "source_change")
        self.room.return_value = ("654321", .94)
        self.assertEqual(self.read(4, source="new")["reason"], "room_change")
        self.layout.return_value = "full"
        self.assertEqual(self.read(5, source="new")["reason"], "layout_change")
        self.assertEqual(self.read(5, source="new")["status"], "clock_error")
        self.terminal.return_value = .99
        self.assertEqual(self.read(6)["status"], "settlement")
        self.layout.return_value = None
        self.assertEqual(self.read(7)["status"], "layout_mismatch")
        self.assertTrue(self.scanner.read(None, 8)["clear"])

    def test_dropped_change_survives_newest_frame_and_canvas_transfers_once(self):
        worker = DesktopCapture(lambda: (0, 0, *fast.H5_ENCODED_SIZE), fast_scan=True)
        self.addCleanup(worker.close)

        def emit(blue):
            stamp = perf_counter_ns()
            worker._publish(Image.new("RGB", fast.H5_ENCODED_SIZE, color=(20, 130, blue)),
                            dict(backend="mss", region=(0, 0, *fast.H5_ENCODED_SIZE),
                                 capture_ns=stamp, snapshot_ns=stamp))

        emit(100)
        self.labels.return_value = ("fold",) + (None,)*8
        emit(101)
        emit(102)
        notice = worker.latest_notice()
        self.assertEqual(notice["last_clear_seq"], 1)
        self.assertFalse(notice["clear"])
        notice["last_clear_seq"] = -1
        self.assertEqual(worker.latest_notice()["last_clear_seq"], 1)
        _, _, image, _, _ = worker.poll()
        self.addCleanup(image.close)
        self.assertEqual(worker.last_timing["queue_skipped"], 2)
        self.assertEqual(worker.last_timing["fast90"]["seq"], 2)
        json.dumps(worker.last_timing)
        emit(104)
        canvas = worker.take_canonical()
        self.assertEqual(tuple(canvas[0, 0]), (102, 130, 20))
        self.assertFalse(canvas.flags.writeable)
        self.assertIsNone(worker.take_canonical())
        self.assertEqual(worker.stats()["fast_valid"], 4)
        worker._fallback(RuntimeError("simulated fallback"))
        self.assertEqual(worker.latest_notice()["last_clear_seq"], 4)
        self.assertTrue(worker.latest_notice()["clear"])
        worker._fail(RuntimeError("simulated error"))
        with self.assertRaises(CaptureError):
            worker.latest_notice()


class Timing90(TestCase):
    def test_superseded_is_not_a_display_and_normalization_precedes_fast_scan(self):
        ms = 1_000_000
        timings = CaptureTimings()
        sample = dict(clock="perf_counter_ns", source="capture", endpoint="frame_widgets_idle",
                      capture_ns=0, snapshot_ns=2*ms, widgets_start_ns=50*ms, widgets_ns=55*ms,
                      capture84=dict(normalized_ns=6*ms, ready_ns=20*ms, polled_ns=26*ms))
        timings.record(sample)
        timings.record(dict(sample, capture_ns=ms, superseded90=True, widgets_ns=99*ms))
        report = timings.snapshot()
        self.assertEqual(report["latest"], "superseded")
        self.assertEqual(report["totals"]["superseded"], 1)
        self.assertEqual(report["totals"]["displayed"], 1)
        for key, value in (("capture_to_widgets_ms", 55), ("widgets_ms", 5), ("fast_scan_ms", 14),
                           ("normalize_ms", 4), ("capture_queue_ms", 6)):
            self.assertEqual(report["metrics"][key]["p50_ms"], value)
        self.assertEqual(report["metrics"]["processing_ms"]["n"], 2)
        self.assertIn("新帧变化清屏", timings.summary())
