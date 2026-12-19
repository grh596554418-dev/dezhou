"""Closed recording tests. Real temporary movies and databases, no desktop capture."""
from contextlib import closing
from dataclasses import replace
import json
from pathlib import Path
import time
from unittest import TestCase
from unittest.mock import patch

from PIL import Image

from poker_ai_pro import batch115 as files
from poker_ai_pro.audit import hash_file
from poker_ai_pro.calibration import H5_ENCODED_SIZE
from poker_ai_pro.history import store
from poker_ai_pro.observation import Field
from poker_ai_pro.offline_review import (continuous176,import263,live_recording as live,
    report263,review182,roster262,whole262)
from tests import test_import183 as fixture, test_recording82 as recording, test_panel82 as panel


def observe(frame,frame_id,source,timestamp):
    i=int(frame_id.split(":")[-1])
    raw=recording.observe(frame,frame_id,source,timestamp)
    fields=dict(raw.fields)
    fields.pop("hand.winner_nets",None)
    stacks=[991,994]+[997]*7
    if i>=9:
        stacks[0]=None
    fields.update({f"seat.{s}.stack_candidate":Field(v,.99) for s,v in enumerate(stacks,1)})
    return replace(raw,fields=fields)


def secondary(frame,frame_id,source,timestamp):
    # review182 numbers its selected frames locally, but preserves the primary clock.
    i=(timestamp-10)//350_000_000
    obs=observe(frame,f"live:{i}",source,timestamp)
    if i>=9:
        obs.fields["seat.1.stack_candidate"]=Field(1027,.99)
    return replace(obs,frame_id=frame_id)


class Report263(TestCase):
    def prepare(self,*,dense=False):
        helper=fixture.Import183()
        self.addCleanup(helper.doCleanups)
        f=helper.prepare()
        if dense:
            aux=continuous176.Continuous(f.video,capacity=12)
            try:
                stamps=[json.loads(line)[0] for line in f.frames.read_text("utf-8").splitlines()]
                with Image.new("RGB",H5_ENCODED_SIZE,"#234561") as frame:
                    for ns in sorted(stamps+[100_000_000]):
                        for _ in range(100):
                            if not aux._q.full():
                                break
                            time.sleep(.01)
                        aux.offer(frame,dict(capture_ns=ns,region=(0,0,*H5_ENCODED_SIZE),backend="mss"))
            finally:
                aux.close()
            self.assertEqual(aux.dropped,0)
            for mod,read in ((live,observe),(review182,secondary)):
                self.enterContext(patch.object(mod,"ReplayVision")).return_value.read.side_effect=read
                self.enterContext(patch.object(mod,"StateTracker")).return_value.apply.side_effect=recording.track
        return f

    def test_recheck_inserts_only_in_isolated_copy_and_reuse_is_read_only(self):
        f=self.prepare(dense=True)
        original=[hash_file(p) for p in (f.history,f.video,f.status)]
        dest=f.root/"isolated"
        r=review182.recheck(f.video,dest,f.history,workers=1)
        self.assertEqual(original,[hash_file(p) for p in (f.history,f.video,f.status)])
        self.assertEqual((r["inserted"],r["pending"],r["import183"]["pending"]),(1,0,1))
        desc=r["import263"]
        data=files.read(desc["path"])
        self.assertEqual(data["fragments"]["1"]["history_id"],1)
        self.assertEqual(data["groups"][0]["origin"],"whole")
        self.assertEqual(hash_file(Path(desc["backup"]["path"])),desc["backup"]["sha256"])
        self.assertEqual(desc["backup"]["hands"],0)
        self.assertIn("副本新增 1 手",r["session185"]["summary"])
        text=Path(r["session185"]["path"]).read_text("utf-8-sig")
        self.assertIn("已由整手覆盖",text)
        self.assertIn("库内编号 1",text)
        history=dest/"history.sqlite"
        with closing(store.connect(history,read_only=True)) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM hands").fetchone()[0],1)
        old=hash_file(history)
        with patch.object(import263,"commit",side_effect=AssertionError), \
                patch.object(whole262,"build",side_effect=AssertionError):
            reused=live.archive_recording(dest/f.video.parent.name/f.video.name,
                                  dest/"replay.sqlite",history,dest/"pending.sqlite")
        self.assertEqual((reused["inserted"],reused["import263"]["existing"]),(0,1))
        self.assertEqual(old,hash_file(history))
        self.assertIn("已在库 1 手",reused["session185"]["summary"])
        self.assertEqual(files.read(desc["path"]),data)
        with store.transaction(history) as db:
            db.execute("UPDATE events SET amount=amount+1 WHERE kind='blind'")
        changed=hash_file(history)
        checked=live.archive_recording(dest/f.video.parent.name/f.video.name,
                                     dest/"replay.sqlite",history,dest/"pending.sqlite")
        self.assertEqual((checked["import263"]["blocked"],checked["import263"]["existing"]),(1,0))
        self.assertEqual(hash_file(history),changed)

    def test_unresolved_block_stays_blocked_on_read_only_refresh(self):
        helper=fixture.Import183()
        self.addCleanup(helper.doCleanups)
        f=helper.prepare(frames=11)
        with patch.object(import263,"_scan",return_value={1:dict(status="blocked",reason="玩法冲突")}):
            initial=f.process()
        before=hash_file(f.history)
        with patch.object(import263,"commit",side_effect=AssertionError):
            reused=f.process()
        for r in (initial,reused):
            self.assertEqual((r["import263"]["blocked"],r["import263"]["pending"],r["inserted"]),(1,0,0))
        self.assertEqual(before,hash_file(f.history))

    def test_failure_after_primary_commit_is_retryable_and_keeps_backup(self):
        f=self.prepare()
        with patch.object(import263,"commit",side_effect=OSError("整手核验错误")):
            with self.assertRaisesRegex(OSError,"整手核验错误"):
                f.process()
        status=json.loads(f.status.read_bytes())
        self.assertEqual((status["stage"],status["failed_stage"],f.hands()),("failed","importing",1))
        self.assertEqual(len(list((f.root/"history_backups").glob("*.sqlite"))),1)
        retried=f.process()
        self.assertEqual((retried["inserted"],retried["import263"]["existing"],f.hands()),(0,1,1))

    def test_missing_receipt_after_whole_commit_never_duplicates(self):
        f=self.prepare(dense=True)
        def run():
            return live.archive_recording(f.video,f.archive,f.history,f.pending,workers=1)
        with patch.object(report263,"publish",side_effect=OSError("回执未保存")):
            with self.assertRaisesRegex(OSError,"回执未保存"):
                run()
        self.assertEqual(f.hands(),1)
        retry=run()
        self.assertEqual((retry["inserted"],retry["import263"]["existing"],f.hands()),(0,1,1))

    def test_legacy_regroup_by_main_span_preserves_every_original_fragment(self):
        index=dict(hands=[dict(number=n,parts=[dict(id=n+10,start=n*10,end=n*10+9)]) for n in range(1,5)])
        old={90:[dict(fragment=1,main=[10,19]),dict(fragment=2,main=[20,29])]}
        rows=list(report263._regroup(index,old))
        self.assertEqual([(k,[p["id"] for p in g["parts"]]) for g,k in rows],
                         [(90,[11,12]),(None,[13]),(None,[14])])
        self.assertEqual(len(index["hands"]),4)
        with self.assertRaises(ValueError):
            list(report263._regroup(index,dict(old,other=old[90])))

    def test_panel_keeps_current_coverage_on_reuse_and_accepts_legacy_summary(self):
        for current in (True,False):
            f=panel.Panel82()
            f.setUp()
            try:
                receipt=dict(status="completed",summary="已在库 2 手")
                if current:
                    receipt.update(coverage263=True)
                f.archive.return_value.update(reused=True,session185=receipt)
                f.v.toggle_play()
                f.v.toggle_play()
                f.finish()
                text=f.v.archive_status.configure.call_args.kwargs["text"]
                self.assertIn("已在库 2 手" if current else "复用上次报告，本次新增 0 手",text)
            finally:
                f.doCleanups()

    def test_context_retry_only_for_confirmed_template_and_no_strong_conflict(self):
        known={"原名":"原名","确认昵称":"确认昵称"}
        rows=[(i,[dict(name="原名",raw=None,manual=False),dict(name=None,raw=None,manual=False)])
              for i in range(3)]
        chips=[(s,i,None) for i in range(3) for s in (1,2)]
        self.enterContext(patch.object(roster262,"_inputs",return_value=(rows,[0,1,2])))
        def native(video,times,start,end,seats,inks):
            inks.update({(s,i):object() for s,i,_ in chips})
            return chips
        self.enterContext(patch.object(roster262,"_native",side_effect=native))
        self.enterContext(patch.object(roster262,"_directory",return_value=known))
        def check(score,strong):
            def read(samples,*a,**kw):
                if len(samples)==6:
                    return [(2,i,"确认昵称",0,73.,False) for i in range(3)]
                return [(2,i,"疑似误字",80 if strong and i==0 else 0,80.,False) for i in range(3)]
            with patch.object(roster262,"_read_chips",side_effect=read), \
                    patch.object(roster262,"_template_score",return_value=score):
                return roster262.resolve_hand(Path("video.mp4"),dict(total=3,video_sha256="v",frames_sha256="f"),
                    dict(start=0,end=2),Path("history.sqlite"),[1,2])
        self.assertEqual(check(.85,False)["names"][2],"确认昵称")
        self.assertEqual(check(None,False)["missing"],[2])
        self.assertEqual(check(.85,True)["missing"],[2])
