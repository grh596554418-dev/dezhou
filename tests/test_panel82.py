"""Mocked desktop lifecycle. No real capture, recording, archive, database or Tk."""
from concurrent.futures import wait
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, get_ident
from time import perf_counter_ns
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from poker_ai_pro.offline_review import desktop82, panel
from poker_ai_pro.offline_review.ranges import RouteAction
from poker_ai_pro.seat_rules import CLOCKWISE_SEATS


def wager():
    rows=[dict(seat=s,bet=dict(value=60 if s==9 else 0,status="known")) for s in range(1,10)]
    payload=dict(status=dict(frame="live:1",state="ok",hand="H",street="turn"),
        table_readings=dict(frame="live:1",surface="table",boundary=("desktop","T","H","turn"),seats=rows))
    observed=SimpleNamespace(hand="H",actions=[RouteAction("turn",9,"raise",42),RouteAction("turn",8,"call",60)])
    record=dict(ledger_status="READY",input_snapshot=dict(
        state=dict(hand_id="H",street="turn",contributions=[0]*8+[60]),
        replay=dict(hand_id="H",hero_seat=1,panel_route=[asdict(move) for move in observed.actions])))
    return payload,observed,record


class Panel82(TestCase):
    def setUp(self):
        self.folder=TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.folder_path=Path(self.folder.name)
        self.video=self.folder_path/"video.mp4"
        self.archive=self.enterContext(patch("poker_ai_pro.offline_review.live_recording.archive_recording"))
        self.archive.return_value=dict(archived=4,inserted=2,pending=1,skipped=1)
        self.enterContext(patch.object(panel,"DEFAULT_HISTORY",self.folder_path/"history.sqlite"))
        self.enterContext(patch.object(panel,"DEFAULT_REPLAY_DB",self.folder_path/"archive.sqlite"))
        v=self.v=panel.Panel.__new__(panel.Panel)
        v.root,v.play_button,v.retry_button,v.archive_status=Mock(),Mock(),Mock(),Mock()
        v.frames,v.recording_path,v.path_box=Mock(),Mock(),Mock()
        v.header,v.footer,v.opponent_text,v.preview=Mock(),Mock(),Mock(),Mock()
        v.identities,v.write,v.tracker,v.readouts=Mock(),Mock(),Mock(),Mock()
        v.readouts.seat_order=CLOCKWISE_SEATS
        v.desktop=True
        v.done=v.closing=v.playing=False
        v.play_callback=v.training_advice=v.training_result=v.training_timer=v.training_poll=None
        v.g54=v.vision=v.desktop_decision=v.formal_timer=v.wager_timer=v.archive=v.expiry_timer=None
        v.recording=v.recording_session=v.recording_job=v.recording_poll=v.recording_worker=None
        v.args=SimpleNamespace(demo=True)
        self.recording=Mock(video=self.video,count=15)
        self.enterContext(patch("poker_ai_pro.offline_review.live_recording.LiveRecording",return_value=self.recording))

    def finish(self):
        job=self.v.recording_job
        if job is not None:
            self.assertFalse(wait([job],timeout=5).not_done)
            self.v.poll_recording()
        self.assertIsNone(self.v.recording_job)

    def test_opponent_increment_is_not_target_and_uses_display_order(self):
        payload,observed,record=wager()
        for result in (None,record):
            text=desktop82.opponent_wager(payload,observed,result)
            self.assertIn("2号位 加注到 60",text)
            self.assertIn("本次投入 42",text)
        observed.actions=[RouteAction("turn",9,"bet",60)]
        self.assertIn("下注 60",desktop82.opponent_wager(payload,observed))
        observed.actions.append(RouteAction("turn",1,"raise",120))
        self.assertFalse(desktop82.opponent_wager(payload,observed))
        for mutate in (lambda d:d["status"].update(hand="next"),
                       lambda d:d["status"].update(street="river"),
                       lambda d:d["status"].update(state="amount_unconfirmed"),
                       lambda d:d["table_readings"].update(surface="lobby"),
                       lambda d:d["table_readings"]["seats"][8]["bet"].update(status="provisional"),
                       lambda d:d["table_readings"]["seats"][8]["bet"].update(value=80),
                       lambda d:d["table_readings"]["seats"][8]["bet"].update(prior_contribution={"amount":60})):
            bad=deepcopy(payload)
            mutate(bad)
            self.assertFalse(desktop82.opponent_wager(bad,observed,record))
        observed.actions=[RouteAction("turn",9,"raise",42),RouteAction("turn",None,"unknown")]
        self.assertFalse(desktop82.opponent_wager(payload,observed))

    def test_wager_expires_and_training_wraps(self):
        payload,observed,result=wager()
        v=self.v
        v.observed_route,v.training_result=observed,result
        v.show_opponent(payload)
        self.assertIn("加注到 60",v.opponent_text.configure.call_args.kwargs["text"])
        delay,expire=v.root.after.call_args.args
        self.assertEqual(delay,2000)
        expire()
        v.opponent_text.configure.assert_called_with(text="")
        self.assertIsNone(v.wager_timer)
        v.training_text=Mock()
        v.resize_advice(SimpleNamespace(width=920))
        self.assertLess(v.training_text.configure.call_args.kwargs["wraplength"],920)
        v.resize_advice(SimpleNamespace(width=1180))
        self.assertGreater(v.training_text.configure.call_args.kwargs["wraplength"],920)

    def test_pause_seals_and_archives_off_tk_then_explicit_retry_same_video_only(self):
        v=self.v
        v.toggle_play()
        v.recording_path.set.assert_called_once_with(str(self.video))
        v.recording_started=perf_counter_ns()-3_661_000_000_000
        self.assertIn("01:01:01",v.recording_status())
        caller=get_ident()
        threads=[]
        self.recording.close.side_effect=lambda:threads.append(get_ident())
        self.archive.side_effect=[OSError("database is locked"),self.archive.return_value]
        v.toggle_play()
        self.finish()
        self.assertFalse(v.playing)
        self.assertIsNone(v.recording)
        self.assertNotEqual(threads,[caller])
        self.assertTrue(v.recording_session.error)
        self.assertIn("数据库正在使用",v.archive_status.configure.call_args.kwargs["text"])
        v.retry_button.configure.assert_called_with(state="normal")
        v.retry_recording()
        self.finish()
        v.retry_recording()
        self.assertEqual(self.archive.call_count,2)
        self.assertEqual([c.args[0] for c in self.archive.call_args_list],[self.video,self.video])
        self.recording.close.assert_called_once()
        self.assertIn("归档完成",v.archive_status.configure.call_args.kwargs["text"])
        self.assertEqual(v.recording_session.error,"")
        self.assertFalse(list(self.folder_path.iterdir()))

    def test_close_waits_without_blocking_and_does_not_submit_twice(self):
        v=self.v
        entered,release=Event(),Event()
        def process(*args,progress):
            progress(dict(stage="reading",processed=7,total=15,attempt=1))
            entered.set()
            release.wait(5)
            return self.archive.return_value
        self.archive.side_effect=process
        v.toggle_play()
        try:
            v.close()
            self.assertTrue(entered.wait(3))
            v.close()
            v.poll_recording()
            self.assertIn("7/15",v.archive_status.configure.call_args.kwargs["text"])
            self.assertIn("完成后退出",v.archive_status.configure.call_args.kwargs["text"])
            v.root.destroy.assert_not_called()
            v.retry_recording()
        finally:
            release.set()
            self.finish()
        self.archive.assert_called_once()
        v.root.destroy.assert_called_once()

    def test_unsealed_recording_never_retried_and_second_close_is_explicit(self):
        v=self.v
        self.recording.close.side_effect=OSError("disk full")
        v.toggle_play()
        v.close()
        self.finish()
        self.assertFalse(v.closing)
        v.root.destroy.assert_not_called()
        v.retry_recording()
        self.archive.assert_not_called()
        self.assertIn("封存失败",v.archive_status.configure.call_args.kwargs["text"])
        v.close()
        self.recording.close.assert_called_once()
        v.root.destroy.assert_called_once()

    def test_failure_path_releases_capture_and_preserves_progress(self):
        v=self.v
        v.toggle_play()
        v.advance=Mock(side_effect=RuntimeError("vision failed"))
        v.play_next()
        self.finish()
        self.assertFalse(v.playing)
        self.assertIn("vision failed",v.last_notice)
        self.recording.close.assert_called_once()
        self.archive.assert_called_once()
        v.play_button.configure.assert_called_with(state="normal")
        self.assertIsNone(v.review_input)

    def test_initialization_error_and_no_frames_do_not_open_archive(self):
        v=self.v
        self.recording.count=0
        v.identities.directory.reload.side_effect=ValueError("bad lookup")
        v.toggle_play()
        self.finish()
        self.assertFalse(v.playing)
        self.recording.close.assert_called_once()
        self.archive.assert_not_called()
        self.assertIn("初始化失败",v.last_notice)

