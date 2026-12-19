"""The companion movie never replaces the sealed evidence video."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import json

import cv2
import numpy as np
from PIL import Image

from poker_ai_pro.calibration import H5_ENCODED_SIZE
from poker_ai_pro.offline_review import archive82, desktop82, playback213 as player
from poker_ai_pro.offline_review.live_recording import LiveRecording
from poker_ai_pro.offline_review.identities import SeatIdentity


class Playback213(TestCase):
    def make(self, times):
        parent=Path(self.enterContext(TemporaryDirectory()))
        recording=LiveRecording(parent)
        self.addCleanup(recording.close)
        for i,stamp in enumerate(times):
            with Image.new("RGB",H5_ENCODED_SIZE,(20*i%256,96,25)) as frame:
                recording.capture(frame,stamp,(SeatIdentity(),)*9)
        recording.close()
        return recording

    def test_vfr_no_transcode_and_no_reordering_even_across_pause(self):
        times=[12_000_000,180_000_000,550_000_000,4_120_000_000,4_220_000_000]
        rec=self.make(times)
        folder=rec.video.parent
        originals={p:p.read_bytes() for p in folder.iterdir()}
        result=player.export(rec.video)
        self.assertEqual(result["gaps"],1)
        self.assertIn("3.570 秒",(folder/player.NOTE).read_text(encoding="utf-8-sig"))
        self.assertLess(abs(result["duration"]/result["span"]-1),.01)
        src,out=cv2.VideoCapture(str(rec.video)),cv2.VideoCapture(str(folder/player.MOVIE))
        try:
            for stamp in times:
                ok,before=src.read()
                good,after=out.read()
                self.assertTrue(ok and good)
                self.assertTrue(np.array_equal(before,after))
                self.assertAlmostEqual(out.get(cv2.CAP_PROP_POS_MSEC),(stamp-times[0])/1e6,delta=.1)
            self.assertFalse(out.read()[0])
        finally:
            src.release()
            out.release()
        for path,data in originals.items():
            self.assertEqual(path.read_bytes(),data)

    def test_short_and_long_clips(self):
        rec=self.make([1,125_000_000])
        report=player.export(rec.video)
        self.assertLess(abs(report["duration"]/report["span"]-1),.01)
        # A two-hour clock with sparse, irregular samples is quantized from
        # absolute offsets. No large frame buffers are needed to test timing.
        with rec.video.open("rb") as source:
            _,data=player._trailer(source)
        length,_=player._retime(data,[1,7200*player.SECOND+1])
        self.assertLess(abs(length/7200-1),.01)

    def test_reject_mismatched_timestamps_and_sample_count(self):
        rec=self.make([1,100_000_001,200_000_001])
        folder=rec.video.parent
        state=json.loads(archive82.state_path(rec.video).read_bytes())
        with rec.video.open("rb") as source:
            _,data=player._trailer(source)
        with self.assertRaises(ValueError):
            player._retime(data,[1,200_000_001])
        (folder/"frames.jsonl").write_bytes(b"changed")
        self.assertIsNone(player.after_stop(rec.video))
        self.assertFalse((folder/player.MOVIE).exists())
        self.assertIn("未完成",(folder/player.NOTE).read_text(encoding="utf-8-sig"))
        self.assertEqual(json.loads(archive82.state_path(rec.video).read_bytes()),state)

    def test_background_only_and_export_failure_does_not_stop_archive(self):
        rec=self.make([1,100_000_001])
        self.assertFalse((rec.video.parent/player.MOVIE).exists())
        session=desktop82.Session(rec.video,2,"00:00:01")
        with (patch.object(player,"export",side_effect=OSError("no space")),
              patch("poker_ai_pro.offline_review.live_recording.archive_recording") as archive):
            session.run(rec,None,None)
        archive.assert_called_once()
        self.assertTrue(session.sealed)
        self.assertIsNone(session.playback213)
