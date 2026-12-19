"""Exercise the real panel polling and recording clock with synthetic PIL frames."""
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from PIL import Image

from poker_ai_pro.observation import Observation,Field
from poker_ai_pro.offline_review import capture84,panel
from poker_ai_pro.offline_review.identities import SeatIdentity


class Panel84(TestCase):
    def setUp(self):
        self.v = v = panel.Panel.__new__(panel.Panel)
        self.clock = self.enterContext(patch.object(panel,"perf_counter_ns"))
        self.camera = camera = Mock()
        camera.stats.return_value=dict(captured=14,delivered=2,dropped=12,empty=0,
                                       backend="mss",queued=0,capacity=1)
        self.factory = self.enterContext(patch.object(capture84,"DesktopCapture",return_value=camera))
        self.enterContext(patch.object(panel.ImageTk,"PhotoImage"))
        v.desktop=v.playing=True
        v.args=SimpleNamespace(ldplayer=False,desktop=(10,20,556,984),demo=False)
        v.capture_worker=v.capture_stats=v.capture_last_ns=None
        v.capture_expired=0
        v.recording=Mock(count=3,video=Path("unused")/"video.mp4")
        v.active=8
        v.expiry_timer=v.play_callback=None
        v.latest={"test":"prior"}
        v.root=v.footer=v.stage=v.header=v.preview=Mock()
        v.stage.winfo_height.return_value=500
        v.recording_status=v.write=v.show_opponent=Mock()
        v.vision,v.tracker,v.identities,v.observed_route=Mock(),Mock(),Mock(),Mock()
        v.observed_route.actions=[]
        v.identities.rows.return_value=(SeatIdentity(),)*9
        v.update_identities=lambda x:x
        v.g54=v.training_advice=v.archive=None
        v.latency_stream=Mock()
        v.latency=[]
        v.live_recommendation=Mock(return_value=None)
        v.clear=Mock()
        self.stamp=1_000_000_000
        self.clock.return_value=self.stamp+500_000_000
        self.enterContext(patch.object(panel,"panel_payload",return_value={"status":{}}))

    def frame(self,age=250_000_000):
        v=self.v
        frame=Image.new("RGB",(556,984))
        self.addCleanup(frame.close)
        stamp=self.stamp
        self.camera.last_timing=dict(seq=13,backend="mss",capture_ns=stamp,snapshot_ns=stamp+50_000_000,
                                     ready_ns=stamp+100_000_000,polled_ns=stamp+age)
        self.camera.poll.return_value=7,stamp,frame,"desktop","live"
        v.vision.read.return_value=Observation("desktop:3","desktop",stamp,"h5",{"surface":Field("table",.95)})
        v.tracker.apply.return_value=SimpleNamespace(hand_id="h",street="turn",evidence="desktop:3",
                                                     status="ok",hero_to_act=True,table_id=None)
        return frame

    def test_empty_poll_never_extends_an_existing_frame_or_increments_index(self):
        v=self.v
        self.camera.poll.return_value=None
        v.expiry_timer="prior"
        v.play_next()
        self.assertEqual(v.active,8)
        self.assertEqual(v.expiry_timer,"prior")
        self.assertEqual(v.latest,{"test":"prior"})
        v.root.after.assert_called_once_with(15,v.play_next)
        v.recording.capture.assert_not_called()
        self.camera.start.assert_called_once()
        self.assertEqual(self.factory.call_args.kwargs["capacity"],1)
        self.assertEqual(self.factory.call_args.args[0](),v.args.desktop)

    def test_capture_timestamp_is_used_for_evidence_and_ui_deadline(self):
        v=self.v
        image=self.frame()
        self.assertTrue(v.advance())
        self.assertEqual(v.active,9)
        self.assertEqual(v.vision.read.call_args.args[1:],("desktop:3","desktop",self.stamp))
        self.assertEqual(v.recording.capture.call_args.args[1],self.stamp)
        self.assertEqual(v.readings_started,self.stamp)
        self.assertEqual(v.latency[0]["index"],3)
        report=v.latency[0]["latency80"]
        self.assertEqual((report["capture_ns"],report["capture_ms"],report["capture_queue_ms"]),
                         (self.stamp,50.,150.))
        self.assertEqual(report["vision_ms"],250.)
        self.assertEqual(report["snapshot_to_widgets_ms"],450.)
        self.assertEqual(report["capture84"]["seq"],13)
        self.assertEqual(report["capture84"]["stats"]["dropped"],12)
        self.assertEqual(v.live_delay(),1500)
        self.assertEqual(v.root.after.call_args.args[0],1500)
        with self.assertRaises(ValueError):
            image.getpixel((0,0))

    def test_stale_or_reordered_frame_disposed_before_ocr(self):
        v=self.v
        for age in (panel.LIVE_FRAME_NS,250_000_000):
            image=self.frame(age)
            if age<panel.LIVE_FRAME_NS:
                v.capture_last_ns=self.stamp
            self.assertIsNone(v.advance())
            with self.assertRaises(ValueError):
                image.getpixel((0,0))
        self.assertEqual(v.capture_expired,2)
        v.vision.read.assert_not_called()
        v.recording.capture.assert_not_called()
        self.assertEqual(v.active,8)

    def test_pause_releases_queue_and_new_play_uses_another_worker(self):
        v=self.v
        self.camera.poll.return_value=None
        v.poll_capture()
        v.play_button,v.closing,v.done,v.recording_job=Mock(),False,False,None
        v.recording_started=self.stamp
        v.start_archive=Mock()
        v.toggle_play()
        self.assertFalse(v.playing)
        self.camera.close.assert_called_once()
        self.assertIsNone(v.capture_worker)
        self.assertEqual(v.capture_stats["dropped"],12)
        second=Mock()
        second.poll.return_value=None
        second.stats.return_value=self.camera.stats.return_value
        self.factory.return_value=second
        v.args.capture_backend="dxcam"
        v.poll_capture()
        self.assertIs(v.capture_worker,second)
        self.assertEqual(self.factory.call_args.kwargs["backend"],"dxcam")
        v.stop_capture()
        v.stop_capture()
        second.close.assert_called_once()

    def test_slow_ocr_may_be_recorded_but_no_stale_recommendation(self):
        v=self.v
        self.frame()
        def slow(*_):
            self.clock.return_value=self.stamp+panel.LIVE_FRAME_NS
            return Observation("desktop:3","desktop",self.stamp,"h5",{})
        v.vision.read.side_effect=slow
        self.assertTrue(v.advance())
        v.live_recommendation.assert_not_called()
        v.recording.capture.assert_called_once()
        v.clear.assert_called_once()
        self.assertIsNone(v.latest)
