"""No desktop or production data. Polling is deliberately stalled."""
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from unittest import TestCase
from unittest.mock import patch

from PIL import Image
import cv2
import json

from poker_ai_pro.calibration import H5_ENCODED_SIZE
from poker_ai_pro.offline_review import archive82, continuous176 as stream, desktop82
from poker_ai_pro.offline_review.capture84 import DesktopCapture
from poker_ai_pro.offline_review.identities import SeatIdentity
from poker_ai_pro.offline_review.live_recording import LiveRecording


def timing(i):
    return dict(capture_ns=1_000_000_000+i*100_000_000,backend="mss",region=(0,0,*H5_ENCODED_SIZE))


def frame(i):
    return Image.new("RGB",H5_ENCODED_SIZE,(30+i*24,20,10))


class Evidence176(TestCase):
    def setUp(self):
        self.tmp = self.enterContext(TemporaryDirectory())
        self.main = LiveRecording(Path(self.tmp))
        self.video = self.main.video
        self.addCleanup(self.main.close)

    def make(self,capacity=6):
        aux = self.main.continuous176 = stream.Continuous(self.video,capacity)
        self.addCleanup(aux.close)
        return aux

    def test_latest_ocr_keeps_single_frame_while_capture_evidence_preserves_all(self):
        aux = self.make()
        worker = DesktopCapture(lambda:timing(0)["region"],continuous=aux)
        self.addCleanup(worker.close)
        for i in range(6):
            worker._publish(frame(i),timing(i))
        self.assertEqual(worker.stats()["dropped"],5)
        index,ns,pixels,_,_ = worker.poll()
        self.assertEqual(index,0)
        with closing(pixels):
            self.main.capture(pixels,ns,(SeatIdentity(),)*9)
        session = desktop82.Session(self.video,1,"00:00:01")
        with patch("poker_ai_pro.offline_review.live_recording.archive_recording") as archive:
            session.run(self.main,None,None)
        archive.assert_called_once()
        state = json.loads(archive82.state_path(self.video).read_bytes())
        archive82.verify_files(self.video,state)
        seal = stream.verify(self.video,state)
        self.assertEqual((seal["count"],seal["total"],seal["dropped"]),(6,1,0))
        clocks = list(stream.rows(self.video))
        self.assertEqual([r[0] for r in clocks],[timing(i)["capture_ns"] for i in range(6)])
        self.assertEqual(list(archive82.read_evidence(self.video,state))[0][0],clocks[-1][0])
        cap = cv2.VideoCapture(str(aux.movie))
        try:
            for i in range(6):
                ok,image = cap.read()
                self.assertTrue(ok)
                self.assertAlmostEqual(float(image[10,10,2]),30+i*24,delta=9)
            self.assertFalse(cap.read()[0])
        finally:
            cap.release()
        with self.assertRaises(ValueError):
            stream.verify(self.video,dict(state,video_sha256="a"*64))
        aux.index.write_bytes(aux.index.read_bytes()+b"\n")
        with self.assertRaises(ValueError):
            stream.verify(self.video,state)

    def test_slow_writer_never_blocks_capture_and_reports_omitted_sequences(self):
        entered,release,done = Event(),Event(),Event()
        real = stream.disk_usage
        def stall(path):
            entered.set()
            release.wait(5)
            return real(path)
        with patch.object(stream,"disk_usage",stall):
            aux = self.make(1)
            def produce():
                with closing(frame(2)) as image:
                    for i in range(1,7):
                        aux.offer(image,timing(i))
                done.set()
            with closing(frame(0)) as image:
                aux.offer(image,timing(0))
            try:
                self.assertTrue(entered.wait(3))
                producer = Thread(target=produce)
                producer.start()
                self.assertTrue(done.wait(2))
                producer.join()
                aux.stop()
            finally:
                release.set()
            self.main.close()
            aux.close()
            self.assertEqual((aux.count,aux.dropped),(2,5))
            self.assertIn("跳过 5",aux.summary())
            with closing(frame(1)) as image:
                aux.offer(image,timing(7))
            self.assertEqual(len(list(stream.rows(self.video))),2)

    def test_auxiliary_failure_keeps_original_index_and_is_not_accepted(self):
        with patch.object(stream,"disk_usage",side_effect=OSError("disk full")):
            aux = self.make()
            with closing(frame(0)) as img:
                aux.offer(img,timing(0))
                self.main.capture(img,timing(0)["capture_ns"],(SeatIdentity(),)*9)
            self.main.close()
            aux.close()
            self.assertIn("disk full",aux.summary())
            state = json.loads(archive82.state_path(self.video).read_bytes())
            archive82.verify_files(self.video,state)
            with self.assertRaises(ValueError):
                stream.verify(self.video,state)

    def test_legacy_video_has_no_dense_timeline(self):
        self.assertIsNone(stream.verify(self.video,{}))
