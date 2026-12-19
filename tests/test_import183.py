"""End-to-end imports into temporary history with a recorded frame clock."""
from pathlib import Path
import unittest
from unittest.mock import patch

from poker_ai_pro import batch115
from poker_ai_pro.history import store
from poker_ai_pro.offline_review import review182
from tests import test_recording82 as fixture


class Import183(unittest.TestCase):
    def prepare(self,*,known=True,frames=12):
        f = fixture.Recording82()
        f.setUp()
        self.addCleanup(f.doCleanups)
        f.record(frames)
        manifest = f.video.parent / "audit141" / "source.json"
        manifest.parent.mkdir()
        batch115.publish(manifest,dict(kind="live_frame_stream",video=str(f.video.resolve()),
                         history=str(f.history.resolve()),blinds=[3,6],game="classic_squid"))
        if known:
            with store.transaction(f.history) as db:
                for i in range(1,10):
                    store.ensure_player(db,"wepoker",f"Test{i}")
        return f

    def report(self,result):
        data = batch115.read(Path(result["import183"]["path"]))
        self.assertEqual(data["counts"]["inserted"],result["inserted"])
        return data["groups"][0]["parts"][0]

    def test_real_insert_retry_and_redecode(self):
        f=self.prepare()
        first=self.report(f.process())
        self.assertEqual((first["status"],first["history_id"],f.hands()),("inserted",1,1))
        self.assertTrue(f.process()["reused"])
        f.archive=f.root/"fresh.sqlite"
        again=self.report(f.process())
        self.assertEqual((again["status"],again["history_id"],f.hands()),("duplicate",1,1))

    def test_existing_conflicting_hand_blocks(self):
        f=self.prepare()
        self.assertEqual(self.report(f.process())["status"],"inserted")
        with store.transaction(f.history) as db:
            db.execute("UPDATE hands SET button_seat=7")
        f.archive=f.root/"fresh.sqlite"
        part=self.report(f.process())
        self.assertEqual((part["status"],f.hands()),("blocked",1))
        self.assertIn("不一致",part["reason"])

    def test_unresolved_alias_not_created(self):
        f=self.prepare(known=False)
        part=self.report(f.process())
        self.assertEqual((part["status"],f.hands()),("blocked",0))
        self.assertIn("身份",part["reason"])

    def test_secondary_never_grants_access(self):
        f=self.prepare(frames=11)
        def review(video,state,*args,**kwargs):
            path = video.parent/"secondary.json"
            batch115.publish(path,dict(video_sha256=state["video_sha256"],
                             frames_sha256=state["frames_sha256"],parts=[dict(id=1)],verified=[1]))
            return dict(path=str(path),status="completed")
        with patch.object(review182,"run",review):
            result=f.process()
        part=self.report(result)
        self.assertEqual((part["status"],f.hands()),("pending",0))
        self.assertTrue(part["reasons"])
        aux=batch115.read(Path(result["import183"]["path"]))["auxiliary"]
        self.assertEqual((aux["role"],aux["candidate_ids"]),("review_only",[1]))

    def test_legacy_holdout_does_not_leak(self):
        from poker_ai_pro.history import response_models
        f=fixture.Recording82()
        f.setUp()
        self.addCleanup(f.doCleanups)
        f.record()
        with patch.object(response_models,"HELD_OUT_SOURCES",{fixture.hash_file(f.video)}):
            part=self.report(f.process())
        self.assertEqual((part["status"],f.hands()),("blocked",0))
        self.assertIn("留出",part["reason"])
