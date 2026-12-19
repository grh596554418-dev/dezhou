from unittest import TestCase
from unittest.mock import Mock
from tests import test_panel84
from poker_ai_pro.capture import CaptureError
from poker_ai_pro.offline_review import recover138
from types import SimpleNamespace as NS


class Recover138(TestCase):
    def setUp(self):
        self.f = test_panel84.Panel84()
        self.addCleanup(self.f.doCleanups)
        self.f.setUp()
        self.v = self.f.v
        self.f.camera.poll.side_effect = CaptureError("capture_unavailable","transient")
        self.v.footer = Mock()
        self.v.clear_training = Mock()

    def test_retry_nonblocking_and_bounded(self):
        v = self.v
        for i,delay in enumerate(recover138.DELAYS,1):
            v.play_next()
            self.assertEqual(v.root.after.call_args.args[0],delay)
            self.assertTrue(v.playing)
            self.assertEqual(v._attempt138,i)
            self.assertIsNone(v.capture_worker)
            self.assertIsNone(v.g54_input)
        self.assertEqual(self.f.camera.close.call_count,3)
        self.assertEqual(v.identities.start_playback.call_count,3)
        self.assertFalse(v.advance())
        self.assertTrue(v.failed)
        v.recording.capture.assert_not_called()

    def test_no_retry_for_layout_storage_or_demo(self):
        for err in (CaptureError("layout_mismatch","bad"), OSError("disk"), ValueError("time")):
            self.assertFalse(recover138.retry(self.v,err))
        self.v.args.demo = True
        self.assertFalse(recover138.retry(self.v,self.f.camera.poll.side_effect))

    def test_restored_capture_waits_for_new_opening(self):
        v = self.v
        v.play_next()
        self.f.camera.poll.side_effect=None
        self.f.frame()
        from poker_ai_pro.state import TableState
        v.tracker.apply.return_value=TableState(1,'ok',evidence='desktop:3',street='turn')
        self.assertTrue(v.advance())
        v.live_recommendation.assert_not_called()
        obs = NS(status="ok",frame_id="next")
        state = NS(status="ok",evidence="next",street="preflop",hand_start_kind="opening")
        self.assertTrue(recover138.pending(v,obs,state,dict(pot=dict(status="unknown"))))
        self.assertTrue(recover138.pending(v,obs,state,dict(pot=dict(status="balanced"),gap_reason="gap")))
        self.assertFalse(recover138.pending(v,obs,state,dict(pot=dict(status="balanced"))))
        self.assertEqual(v._attempt138,0)
