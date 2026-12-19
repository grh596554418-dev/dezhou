"""Whole import tests use fresh, isolated SQLite databases and manual identity frames."""
from contextlib import closing
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from poker_ai_pro import batch115 as files
from poker_ai_pro.audit import hash_file
from poker_ai_pro.history import store
from poker_ai_pro.offline_review import archive82, hands178, import263, review182, route262, whole262


def publish(video,prefix,data):
    path=video.with_name(prefix+"-"+files._digest(data)[:16]+".json")
    files.publish(path,data)
    return dict(path=str(path),status="completed")


def preflop(n):
    return dict(frame=n,street="preflop",pot=36,pot_display_candidate=36,board=[],
                contributions=[6,3]+[0]*7,stack_candidates=[991,994]+[997]*7,
                action_labels=["fold" if s>=10-n else None for s in range(1,10)])


def scene(folder):
    video=folder/"video.mp4"
    video.write_bytes(b"fixture for manual names")
    frames=folder/"frames.jsonl"
    names=[dict(raw=None,name=f"SeatName{s}",manual=True) for s in range(1,10)]
    frames.write_text("".join(json.dumps([i,names])+"\n" for i in range(12)),encoding="utf8")
    sha=hash_file(video)
    binding=dict(video_sha256=sha,frames_sha256=hash_file(frames))
    state=dict(version=82,sealed=True,total=12,first_ns=0,last_ns=11,**binding)
    archive82.save(video,state)
    history=folder/"history.sqlite"
    with store.transaction(history) as db:
        store.ensure_player(db,"wepoker","SeatName99")
    (folder/"audit141").mkdir()
    files.publish(folder/"audit141"/"source.json",dict(kind="live_frame_stream",game="classic_squid",
                  blinds=[3,6],video=str(video),history=str(history)))
    replay=folder/"replay.sqlite"
    rows=[preflop(i) for i in range(9)]
    cap=dict(key="table1",reason="initial",room="Room9",frames_sha256=binding["frames_sha256"])
    raw=dict(start=0,end_frame=9,capture93=cap,table=["table1",3],video=str(video),sha256=sha,
             classic_squid=True,pending_reasons=["test"],terminal_frames=[9,10],observations=rows)
    with store.transaction(replay) as db:
        db.execute("""INSERT INTO sources(locator,sha256,adapter,platform,imported_utc)
                   VALUES(?,?,'offline_replay','wepoker',?)""",(str(video),sha,store.utc_now()))
        db.execute("""INSERT INTO hands(source_id,external_key,content_hash,legacy_source,
                    button_seat,board_raw,raw_json,review_status)
                    VALUES(1,'hand',?,'offline_replay',3,'',?,'pending')""",
                   (store.digest(raw),store.json_text(raw)))
    archive=SimpleNamespace(db=replay,sha256=sha,events=[{"id":1}])
    group=dict(start=0,end=9,parts=list(hands178.fragments(archive)),status="pending",number=1,
               links=[],mixed=False,pair=[])
    idx=publish(video,"hands178",dict(schema=178,role="review_index_only",hands=[group],**binding))
    opening=route262.prepare(rows,3)
    route=route262.rebuild(rows,3,opening)
    hand=route262.derive(rows,3,route,opening)[0]
    settled=list(rows[-1]["stack_candidates"])
    settled[0]+=hand["payout"]+hand["refund"]
    tail={i:dict(frame=i,capture_ns=i,status="ok",dealer=3,board=[],hero=[],banner=True,
                 stack_candidates=settled,net=None) for i in range(9,12)}
    receipt=review182._receipt(group,list(tail),tail)
    review=publish(video,"review182",dict(schema=182,game="classic_squid",mode="primary_only",
                   role="secondary_review_only",total=12,receipts=[receipt],landmarks=list(tail.values()),**binding))
    return video,state,archive,history,idx,review


class Import263(TestCase):
    def setUp(self):
        temp=TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name).resolve()
        self.args=scene(self.root)
        self.whole=whole262.build(*self.args)
        self.assertEqual(self.whole["complete"],1)

    def counts(self):
        with closing(store.connect(self.args[3],read_only=True)) as db:
            return [db.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
                    for table in ("hands","events","players","sources","audits")]

    def test_receipt_and_idempotence(self):
        result=import263.commit(*self.args,self.whole)
        self.assertEqual(result["inserted"],1)
        self.assertEqual(self.counts(),[1,11,10,1,1])
        snapshot=Path(result["backup"]["path"])
        self.assertEqual(hash_file(snapshot),result["backup"]["sha256"])
        with closing(store.connect(snapshot,read_only=True)) as old:
            self.assertFalse(old.execute("SELECT 1 FROM hands").fetchone())
        with closing(store.connect(self.args[3],read_only=True)) as db:
            row=db.execute("SELECT * FROM hands").fetchone()
            raw=json.loads(row["raw_json"])
            self.assertEqual(row["table_key"],"Room9")
            self.assertEqual(raw["parts"][0]["main"],[0,9])
            self.assertEqual(raw["player_ids"]["1"],2)
            self.assertEqual(db.execute("SELECT count(*) FROM preflop_opportunities").fetchone()[0],8)
        with patch.object(whole262,"build",side_effect=AssertionError("duplicate must not replay OCR")):
            rerun=import263.commit(*self.args,self.whole)
        self.assertEqual(rerun["decisions"][1]["status"],"duplicate")
        self.assertIsNone(rerun["backup"])

    def test_transaction_rollback_and_retry(self):
        initial=self.counts()
        with patch.object(store,"audit_event",side_effect=RuntimeError("interrupt")):
            with self.assertRaises(RuntimeError):
                import263.commit(*self.args,self.whole)
        self.assertEqual(self.counts(),initial)
        self.assertEqual(import263.commit(*self.args,self.whole)["inserted"],1)
        self.assertEqual(len(list((self.root/"history_backups").glob("*.sqlite"))),1)

    def test_held_out_cannot_create_players(self):
        before=self.counts()
        with patch.object(import263.response_models,"training_allowed",return_value=False):
            result=import263.commit(*self.args,self.whole)
        self.assertEqual(result["decisions"][1]["status"],"blocked")
        self.assertEqual(before,self.counts())
        self.assertIsNone(result["backup"])

    def test_changed_result_requires_fresh_build(self):
        modified=deepcopy(self.whole)
        modified["groups"][0]["balances_after"][0]+=100
        with self.assertRaisesRegex(ValueError,"重新核对"):
            import263.commit(*self.args,modified)
        self.assertEqual(self.counts(),[0,0,1,0,0])

    def test_changed_clock_and_wrong_destination(self):
        (self.root/"frames.jsonl").write_text("",encoding="utf8")
        with self.assertRaises(ValueError):
            import263.commit(*self.args,self.whole)
        with self.assertRaises(ValueError):
            import263.commit(*self.args[:3],self.args[2].db,*self.args[4:],self.whole)
        self.assertEqual(self.counts(),[0,0,1,0,0])

    def test_late_conflict_vetoes_before_write(self):
        conflict=dict(status="blocked",reason="已有实时手牌")
        with patch.object(import263.coverage263,"lookup",side_effect=[None,conflict]):
            result=import263.commit(*self.args,self.whole)
        self.assertEqual(result["decisions"][1],conflict)
        self.assertEqual(self.counts(),[0,0,1,0,0])
        self.assertIsNone(result["backup"])

