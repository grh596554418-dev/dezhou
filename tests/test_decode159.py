from unittest import TestCase
from unittest.mock import patch,Mock

import cv2
import numpy as np

from poker_ai_pro.capture import CaptureError
from poker_ai_pro.inspection import offline_frames
from poker_ai_pro.vision import normalized
from poker_ai_pro.offline_review import archive159 as archive,live_recording
from poker_ai_pro.offline_review.archive82 import state_path
from tests import test_recording82 as fixtures
import json


class Decode159(TestCase):
    def test_raw_frame_exact_bgr_and_fallback_pixels(self):
        rng=np.random.default_rng(159)
        for _ in range(3):
            bgr=rng.integers(0,256,(*archive.H5_ENCODED_SIZE[::-1],3),np.uint8)
            with archive.BGRFrame(bgr) as frame:
                dest=np.empty((*archive.REFERENCE_SIZE[::-1],3),np.uint8)
                frame.write(dest)
                recovered=frame.pil()
                self.assertEqual(recovered.tobytes(),cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB).tobytes())
                np.testing.assert_array_equal(dest,normalized(recovered))
            self.assertIsNone(frame.bgr)
            with self.assertRaises(ValueError):
                recovered.getpixel((0,0))

    def test_decode_mismatch_closes_capture(self):
        cap=Mock()
        cap.get.side_effect=[2.,2]
        cap.read.return_value=False,None
        path=Mock(suffix=".mp4")
        with patch.object(cv2,"VideoCapture",return_value=cap):
            with self.assertRaises(CaptureError):
                list(archive.decoded(path,2))
        cap.release.assert_called_once()

    def test_mp4_matches_legacy_and_archives_all_frames(self):
        case=fixtures.Recording82()
        case.setUp()
        self.addCleanup(case.doCleanups)
        case.record(5)
        actual=archive.decoded(case.video,5)
        count=0
        for raw,old in zip(actual,offline_frames(case.video,0,1),strict=True):
            with raw[2] as wrapper,old[2] as rgb:
                self.assertEqual(raw[:2],old[:2])
                self.assertEqual(rgb.tobytes(),wrapper.pil().tobytes())
                count+=1
        self.assertEqual(count,5)
        live_recording.archive_recording(case.video,case.archive,case.history,case.pending,workers=2)
        stats=json.loads(state_path(case.video).read_text(encoding="utf8"))["recognition159"]
        self.assertEqual((stats["parallel"],stats["serial"],stats["fallback"]),(5,0,None))
