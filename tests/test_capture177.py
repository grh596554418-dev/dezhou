"""Reproducible camera-stall comparison. No window, clock replay or real driver."""
from contextlib import closing
from threading import Event
from time import monotonic,sleep
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from PIL import Image

from poker_ai_pro import fast90
from poker_ai_pro.offline_review import capture84
from tests.test_capture84 import Camera,image


class Capture177(TestCase):
    def setUp(self):
        self.camera=Camera()
        self.enterContext(patch.object(capture84,"_open_mss",return_value=self.camera))
        self.enterContext(patch.object(capture84,"H5_ENCODED_SIZE",(8,12)))
        self.source=(0,0,4,6)
        self.started,self.resume=Event(),Event()
        self.frames=[]

    def offer(self,frame,timing):
        self.frames.append((timing["capture_ns"],frame.getpixel((0,0))[0]))

    def start(self):
        worker=capture84.DesktopCapture(lambda:self.source,interval_ms=1,fast_scan=True,continuous=self)
        def cleanup():
            self.resume.set()
            worker.close()
            self.camera.replies.put(None)
            self.assertTrue(worker.wait_closed(4))
        self.addCleanup(cleanup)
        worker.start()
        return worker

    def stalled(self,*args,seq,**kwargs):
        if seq==0:
            self.started.set()
            self.resume.wait(5)
        return dict(status="ok",seq=seq,clear=False)

    def wait_until(self,predicate):
        end=monotonic()+3
        while not predicate():
            self.assertLess(monotonic(),end)
            sleep(.005)

    def test_scan_stalled_then_latest_only_and_separate_recording(self):
        with patch.object(fast90.FastScan,"read",self.stalled):
            worker=self.start()
            self.camera.request()
            self.camera.replies.put(image(1))
            self.assertTrue(self.started.wait(3))
            for i in range(2,8):
                self.camera.request()
                self.camera.replies.put(image(i))
            self.camera.request()
            # A synchronous scanner cannot start the second grab before resume.
            self.assertEqual([v for t,v in self.frames],list(range(1,8)))
            self.assertEqual(worker.stats()["scan_overruns"],5)
            self.assertEqual(worker.latest_notice()["reason"],"scan_overrun")
            self.assertEqual(worker.latest_notice()["last_clear_seq"],6)
            self.assertIsNone(worker.poll())
            self.resume.set()
            self.wait_until(lambda:worker.stats()["fast_scans"]==1)
            _,ns,item,*_=worker.poll()
            with closing(item):
                self.assertEqual((ns,item.getpixel((0,0))[0]),self.frames[-1])
            self.assertEqual(worker.last_timing["seq"],6)
            self.assertEqual(worker.last_timing["queue_skipped"],6)
            self.assertEqual(worker.stats()["scan_rejected"],1)
            self.assertEqual(worker.latest_notice()["last_clear_seq"],6)

    def test_sustained_overload_retains_evidence_without_ui_or_live_ledger(self):
        from poker_ai_pro.offline_review.panel import Panel
        from poker_ai_pro.offline_review.audit141 import interrupted
        second,resume=Event(),Event()
        def block(*args,seq,**kwargs):
            if seq>0:
                second.set()
                resume.wait(5)
            return self.stalled(*args,seq=seq,**kwargs)
        with patch.object(fast90.FastScan,"read",block):
            worker=self.start()
            try:
                self.camera.request()
                self.camera.replies.put(image(1))
                self.assertTrue(self.started.wait(3))
                for i in (2,3):
                    self.camera.request()
                    self.camera.replies.put(image(i))
                self.camera.request()
                self.resume.set()
                self.assertTrue(second.wait(3))
                _,stamp,item,*_=worker.poll()
                with closing(item):
                    self.assertEqual(stamp,self.frames[0][0])
                timing=worker.last_timing
                self.assertTrue(timing["scan_evidence_only"])
                self.assertEqual(worker.latest_notice()["reason"],"scan_overrun")
                view=Panel.__new__(Panel)
                view.capture_worker=worker
                view.tracker=None
                view.async_vision=True
                self.assertTrue(view.freeze_stale92(timing))
                self.assertTrue(view.freeze_stale92(dict(seq=0)))
                self.assertTrue(interrupted(view,None,None,view.freeze_stale92(timing)))
                self.assertFalse(view.freeze_stale92(dict(seq=2)))
            finally:
                resume.set()

    def test_region_change_rejects_inflight_result(self):
        with patch.object(fast90.FastScan,"read",self.stalled):
            worker=self.start()
            self.camera.request()
            self.camera.replies.put(image(1))
            self.assertTrue(self.started.wait(3))
            self.camera.request()
            self.source=(20,40,4,6)
            self.camera.replies.put(image(2))
            self.camera.request()
            self.assertEqual(worker.latest_notice()["reason"],"source_change")
            self.resume.set()
            self.wait_until(lambda:worker.stats()["scan_rejected"]==1)
            self.assertIsNone(worker.poll())
            self.camera.replies.put(image(3))
            self.wait_until(lambda:worker.stats()["queued"])
            _,_,item,*_=worker.poll()
            with closing(item):
                self.assertEqual(item.getpixel((0,0))[0],3)

    def test_scan_failure_clears_queue_and_stops(self):
        with patch.object(fast90.FastScan,"read",side_effect=RuntimeError("bad input")):
            worker=self.start()
            self.camera.request()
            self.camera.replies.put(image(1))
            self.wait_until(lambda:worker.stats()["error"])
            with self.assertRaises(capture84.CaptureError):
                worker.poll()
            self.assertEqual(worker.stats()["queued"],0)
            self.assertEqual(len(self.frames),1)

    def test_native_path_is_pixel_exact_and_owns_rgb(self):
        for size in ((8,12),(4,6),(11,17)):
            shot=SimpleNamespace(size=size,raw=bytearray([5,120,211,34])*(size[0]*size[1]))
            with closing(capture84._normalise(shot,"mss",*size)) as result:
                shot.raw[2]=99
                self.assertEqual(result.tobytes(),Image.new("RGB",(8,12),(211,120,5)).tobytes())
