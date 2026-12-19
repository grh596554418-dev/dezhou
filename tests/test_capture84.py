"""Deterministic camera doubles. No real desktop or optional capture driver."""
from contextlib import closing
from queue import Queue
from threading import Event, Thread, get_ident
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from poker_ai_pro.capture import CaptureError
from poker_ai_pro.offline_review import capture84


def image(i,width=4,height=6):
    return SimpleNamespace(size=(width,height),rgb=bytes([i,12,34])*(width*height))


class Camera:
    def __init__(self):
        self.calls=Queue()
        self.replies=Queue()
        self.threads=[]
        self.closed=Event()

    def grab(self,*args,**kwargs):
        self.threads.append(get_ident())
        self.calls.put((args,kwargs))
        reply=self.replies.get(timeout=3)
        if isinstance(reply,Exception):
            raise reply
        return reply

    def request(self):
        return self.calls.get(timeout=3)

    def close(self):
        self.threads.append(get_ident())
        self.closed.set()

    release=close


class Capture84(TestCase):
    def setUp(self):
        self.dx,self.mss=Camera(),Camera()
        self.open_mss=self.enterContext(patch.object(capture84,"_open_mss",return_value=self.mss))
        self.open_dx=self.enterContext(patch.object(capture84,"_open_dxcam",return_value=self.dx))
        self.enterContext(patch.object(capture84,"H5_ENCODED_SIZE",(8,12)))
        self.area=(10,20,4,6)
        self.region=Mock(side_effect=lambda:self.area)
        self.frames=[]
        convert=capture84._normalise
        def owned(*args):
            item=convert(*args)
            self.frames.append(item)
            return item
        self.enterContext(patch.object(capture84,"_normalise",side_effect=owned))

    def begin(self,**kwargs):
        stream=capture84.DesktopCapture(self.region,interval_ms=1,**kwargs).start()
        def cleanup():
            stream.close()
            self.dx.replies.put(None)
            self.mss.replies.put(None)
            self.assertTrue(stream.wait_closed(3))
            for frame in self.frames:
                frame.close()
        self.addCleanup(cleanup)
        return stream

    def test_latest_only_drop_counts_thread_ownership_and_monotonic_times(self):
        stream=self.begin(capacity=2)
        self.assertIsNone(stream.poll())
        for i in range(5):
            self.assertEqual(self.mss.request()[0][0],dict(left=10,top=20,width=4,height=6))
            self.mss.replies.put(image(i))
        self.mss.request()
        self.assertEqual(stream.stats()["queued"],2)
        index,stamp,frame,source,mode=stream.poll()
        self.assertEqual((index,source,mode),(0,"desktop","live"))
        self.assertEqual(frame.getpixel((1,1)),(4,12,34))
        self.assertEqual(frame.size,(8,12))
        self.assertIsNone(stream.poll())
        for dropped in self.frames[:-1]:
            with self.assertRaises(ValueError):
                dropped.getpixel((0,0))
        stats=stream.stats()
        self.assertEqual((stats["captured"],stats["delivered"],stats["dropped"]),(5,1,4))
        timing=stream.last_timing
        self.assertEqual((timing["capture_ns"],timing["seq"]),(stamp,4))
        clocks=[timing[key] for key in ("request_ns","capture_ns","snapshot_ns","ready_ns","polled_ns")]
        self.assertEqual(clocks,sorted(clocks))
        self.mss.replies.put(image(5))
        self.mss.request()
        self.assertEqual(stream.poll()[0],1)
        self.assertGreater(stream.last_timing["capture_ns"],stamp)
        stream.close()
        self.mss.replies.put(image(6))
        self.assertTrue(stream.wait_closed(3))
        self.assertTrue(self.mss.closed.is_set())
        self.assertEqual(len(set(self.mss.threads)),1)
        self.assertNotIn(get_ident(),self.mss.threads)
        self.assertEqual(frame.getpixel((1,1)),(4,12,34))
        self.open_dx.assert_not_called()

    def test_dxcam_static_none_never_advances_clock_or_duplicates_pixels(self):
        stream=self.begin(backend="dxcam")
        self.assertEqual(self.dx.request(),((),dict(region=(10,20,14,26),new_frame_only=True)))
        self.dx.replies.put(None)
        self.dx.request()
        self.assertIsNone(stream.poll())
        self.assertIsNone(stream.last_timing)
        for pixel in (15,64):
            self.dx.replies.put(np.full((6,4,3),pixel,dtype=np.uint8))
            self.dx.request()
            self.assertIsNone(stream.poll())
        self.assertEqual(stream.stats()["warmup"],2)
        self.assertEqual(self.frames,[])
        self.dx.replies.put(np.full((6,4,3),[1,17,99],dtype=np.uint8))
        self.dx.request()
        index,stamp,frame,_,_=stream.poll()
        with closing(frame):
            self.assertEqual(index,0)
            self.assertEqual(frame.getpixel((0,0)),(1,17,99))
        self.area=(100,210,4,6)
        self.dx.replies.put(None)
        self.assertEqual(self.dx.request()[1]["region"],(100,210,104,216))
        self.assertIsNone(stream.poll())
        self.assertEqual(stream.last_timing["capture_ns"],stamp)
        self.assertEqual(stream.stats()["empty"],2)
        self.open_mss.assert_not_called()

    def test_dxcam_driver_error_discards_pending_and_falls_back_once(self):
        stream=self.begin(backend="dxcam")
        self.dx.request()
        for _ in range(3):
            self.dx.replies.put(np.zeros((6,4,3),dtype=np.uint8))
            self.dx.request()
        self.dx.replies.put(RuntimeError("driver unavailable"))
        self.mss.request()
        self.assertTrue(self.dx.closed.is_set())
        self.assertIsNone(stream.poll())
        self.mss.replies.put(image(44))
        self.mss.request()
        self.assertEqual(stream.poll()[0],0)
        self.assertEqual(stream.last_timing["backend"],"mss")
        self.assertIn("driver unavailable",stream.stats()["fallback_reason"])
        self.assertEqual(stream.stats()["dropped"],3)
        self.open_mss.assert_called_once()

    def test_one_second_of_static_dxcam_uses_fresh_mss_grab(self):
        self.assertEqual(capture84._DX_EMPTY_NS,1_000_000_000)
        elapsed=[0]
        with patch.object(capture84,"perf_counter_ns",side_effect=lambda:elapsed[0]):
            stream=self.begin(backend="dxcam")
            for now in (10,500_000_010,999_999_999,1_000_000_010):
                self.dx.request()
                self.assertIsNone(stream.poll())
                elapsed[0]=now
                self.dx.replies.put(None)
            self.mss.request()
            self.assertTrue(self.dx.closed.is_set())
            self.assertEqual((stream.stats()["empty"],stream.stats()["warmup"]),(4,0))
            self.assertEqual(stream.stats()["backend"],"mss")
            self.assertIsNone(stream.poll())
            elapsed[0]+=1000
            self.mss.replies.put(image(88))
            self.mss.request()
            index,stamp,frame,_,_=stream.poll()
            self.assertEqual((index,stamp,frame.getpixel((1,1))),(0,1_000_000_010,(88,12,34)))

    def test_missing_optional_driver_and_terminal_mss_failure(self):
        self.open_dx.side_effect=ImportError("dxcam unavailable")
        stream=self.begin(backend="dxcam")
        self.mss.request()
        self.mss.replies.put(image(7))
        self.mss.request()
        self.mss.replies.put(OSError("capture denied"))
        self.assertTrue(stream.wait_closed(3))
        with self.assertRaisesRegex(CaptureError,"capture denied"):
            stream.poll()
        self.assertEqual(stream.stats()["queued"],0)
        self.assertTrue(self.mss.closed.is_set())
        self.assertIn("dxcam unavailable",stream.stats()["fallback_reason"])
        with self.assertRaises(ValueError):
            self.frames[0].getpixel((0,0))

    def test_window_loss_cannot_be_repaired_by_switching_backend(self):
        self.region.side_effect=CaptureError("layout_mismatch","window moved",width=4)
        stream=self.begin(backend="dxcam")
        self.assertTrue(stream.wait_closed(3))
        with self.assertRaises(CaptureError) as caught:
            stream.poll()
        self.assertEqual(caught.exception.status,"layout_mismatch")
        self.assertEqual(caught.exception.details["width"],4)
        self.assertTrue(self.dx.closed.is_set())
        self.open_mss.assert_not_called()

    def test_close_never_joins_blocked_grab_and_closes_queued_image(self):
        stream=self.begin()
        self.mss.request()
        self.mss.replies.put(image(5))
        self.mss.request()
        done=Event()
        def stop():
            stream.close()
            stream.close()
            done.set()
        caller=Thread(target=stop)
        caller.start()
        self.assertTrue(done.wait(1))
        caller.join(1)
        self.assertTrue(stream.is_alive())
        self.assertIsNone(stream.poll())
        with self.assertRaises(ValueError):
            self.frames[0].getpixel((0,0))
        self.mss.replies.put(image(6))
        self.assertTrue(stream.wait_closed(3))
        self.assertTrue(self.mss.closed.is_set())
        self.assertEqual(len(self.frames),1)
        with self.assertRaises(RuntimeError):
            stream.start()

    def test_moved_window_invalidates_pending_frame(self):
        stream=self.begin()
        self.mss.request()
        self.area=(-800,17,4,6)
        self.mss.replies.put(image(5))
        self.assertEqual(self.mss.request()[0][0]["left"],-800)
        self.assertIsNone(stream.poll())
        self.assertEqual(stream.stats()["dropped"],1)
        self.mss.replies.put(image(6))
        self.mss.request()
        self.assertEqual(stream.poll()[0],0)
        self.assertEqual(stream.last_timing["region"],self.area)

