"""Clock-driven exact-pixel freeze detection and queue-boundary guards."""
import json
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from poker_ai_pro.offline_review.capture84 import DesktopCapture
from poker_ai_pro.offline_review.freeze92 import FreezeMonitor


class Freeze92(unittest.TestCase):
    def setUp(self):
        self.frame = Image.new("RGB", (11, 17))
        self.addCleanup(self.frame.close)
        self.monitor = FreezeMonitor()

    def sample(self, ms, value=0, source=(0, 0, 11, 17)):
        self.frame.putpixel((10, 16), (0, value, 0))
        return self.monitor.check(self.frame, ms*1_000_000, source)

    def hold(self):
        for second in range(8):
            self.assertFalse(self.sample(second*1000)["blocked"])
        self.assertFalse(self.sample(7999)["blocked"])
        q = self.sample(8000)
        self.assertEqual(q["status"], "frozen")
        self.assertTrue(q["blocked"] and q["gap"])
        self.assertEqual(q["still_ms"], 8000.)

    def test_exact_duration_and_single_pixel_change(self):
        for i in range(1, 30):
            self.assertEqual(self.sample(1000*i, i % 2)["status"], "moving")
        self.assertEqual(self.sample(29100, 1)["status"], "still")

    def test_repeated_pixels_do_not_recover_and_one_flash_is_not_enough(self):
        self.hold()
        self.assertFalse(self.sample(8200)["gap"])
        self.assertEqual(self.sample(8300, 1)["status"], "recovering")
        self.assertEqual(self.sample(8400)["status"], "frozen")
        self.assertTrue(self.sample(8500, 1)["blocked"])
        self.assertTrue(self.sample(8600, 1)["blocked"])
        q = self.sample(8700, 2)
        self.assertEqual(q["status"], "recovered")
        self.assertFalse(q["blocked"])
        self.assertEqual(self.sample(8800, 2)["still_ms"], 100.)

    def test_capture_pause_and_region_switch_are_not_a_continuous_run(self):
        for i in range(8):
            self.sample(i*1000)
        self.assertEqual(self.sample(9000)["still_ms"], 0.)
        self.assertEqual(self.sample(9200, source=(1, 0, 11, 17))["still_ms"], 0.)

    def test_recovery_needs_continuous_captures_from_one_source(self):
        self.hold()
        self.assertTrue(self.sample(8100, 1)["blocked"])
        self.assertTrue(self.sample(10100, 2)["blocked"])
        self.assertTrue(self.sample(10200, 3, "another")["blocked"])
        self.assertFalse(self.sample(10300, 4, "another")["blocked"])

    def test_invalid_clock_is_quarantined_until_new_images(self):
        self.sample(900)
        for stamp in (900_000_000, -1, 1.5, None, False):
            q = self.monitor.check(self.frame, stamp)
            self.assertEqual(q["status"], "invalid")
            self.assertTrue(q["blocked"])
        self.assertTrue(self.sample(1000, 1)["blocked"])
        self.assertFalse(self.sample(1100, 2)["blocked"])
        for kwargs in (dict(hold_ns=0), dict(max_gap_ns=-1), dict(hold_ns=1.5)):
            with self.assertRaises(ValueError):
                FreezeMonitor(**kwargs)

    def test_transition_survives_dropped_images_and_stop_releases_buffers(self):
        worker = DesktopCapture(lambda: (0, 0, 11, 17), fast_scan=True)
        self.addCleanup(worker.close)
        fast = self.enterContext(patch("poker_ai_pro.fast90.FastScan"))
        fast.return_value.read.side_effect = lambda *a, **k: dict(clear=False, status="ok", seq=k["seq"])
        # Simulate two encoded frames collapsing to the same normalized thumbnail.
        self.enterContext(patch("poker_ai_pro.vision.normalized", return_value=np.zeros((2, 2, 3), np.uint8)))

        def push(i, value=0):
            self.frame.putpixel((10, 16), (0, value, 0))
            worker._publish(self.frame.copy(), dict(backend="mss", region=(0, 0, 11, 17),
                                                    capture_ns=i*1_000_000_000))
            return worker.latest_notice()

        for second in range(10):
            q = push(second)
        self.assertTrue(q["freeze92"]["blocked"])
        self.assertEqual(q["last_clear_seq"], 8)
        self.assertFalse(q["clear"])
        q["freeze92"]["gap_seq"] = -1
        self.assertEqual(worker.latest_notice()["freeze92"]["gap_seq"], 8)
        self.assertTrue(push(10, 1)["freeze92"]["blocked"])
        self.assertTrue(push(11, 2)["clear"])
        q = push(12, 2)
        self.assertEqual(q["last_clear_seq"], 11)
        self.assertEqual(q["freeze92"]["gap_seq"], 8)
        self.assertFalse(q["freeze92"]["blocked"])
        worker.poll()[2].close()
        self.assertEqual(worker.last_timing["freeze92"], q["freeze92"])
        json.dumps(worker.last_timing)
        self.assertEqual(worker.stats()["dropped"], 12)
        self.assertEqual(worker.stats()["freeze_events"], 1)
        self.assertEqual(worker.stats()["blocked_frames"], 3)
        self.assertEqual(worker.stats()["recovered_events"], 1)
        self.assertEqual(worker.stats()["fast_valid"], 10)
        worker.close()
        self.assertIsNone(worker.latest_notice())
        self.assertIsNone(worker._freeze)


if __name__ == "__main__":
    unittest.main()
