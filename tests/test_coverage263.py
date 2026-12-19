"""Synthetic covered / new candidates. All writes are to an in-memory fixture."""
from copy import deepcopy
from pathlib import Path
import sqlite3
from unittest import TestCase

from poker_ai_pro.history import store
from poker_ai_pro.offline_review import coverage263, settlement262


class Coverage(TestCase):
    def setUp(self):
        db = self.db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.row_factory = sqlite3.Row
        store.migrate(db)
        self.video = Path("recordings/a/video.mp4").resolve()
        sha,frames = store.digest("video"),store.digest("time")
        self.state = dict(video_sha256=sha,frames_sha256=frames)
        hand = dict(blinds=[2,4],ante=2,undealt=list(range(4,10)),button=3,board=[],
                    streets=["2b2 1b4 3f 2f"],pot=10,payout=10,winner=1,showdown=False,refund=2,net=6)
        before,after = [100,100,100]+[0]*6,[106,96,98]+[0]*6
        proof = settlement262.validate(hand,before,after)
        names = {"1":"甲","2":"乙","3":"丙"}
        part = dict(fragment=1,main=[4,11],evidence_sha256=store.digest("old"))
        self.raw = dict(sha256=sha,hashes={"video.mp4":sha,"frames.jsonl":frames},
                        parts=[part],start=2,end_frame=14,review=hand,actions=proof["actions"],
                        stacks_before=before,balances_at_next_boundary=after,observed_names=names)
        self.index = dict(number=1,start=4,end=11,parts=[dict(id=1,start=4,end=11,dealer=3,board="")])
        self.g = deepcopy(dict(number=1,start=4,end=11,parts=[1],digests=[part["evidence_sha256"]],
                          status="ready",mode="classic_squid",roster=dict(names=names),review=hand,
                          validation=proof,stacks_before=before,balances_after=after))
        db.execute("INSERT INTO sources VALUES(1,?,?,'verified_replay_auto','wepoker','now')",
                   (str(self.video),sha))
        db.execute("""INSERT INTO hands(id,source_id,external_key,content_hash,raw_json,settlement_json,
                    sb,bb,mode,button_seat,board_raw,review_status)
                    VALUES(7,1,'a',?,?,?,2,4,'classic_squid',3,'','verified')""",
                   (store.digest(self.raw),store.json_text(self.raw),store.json_text(hand)))
        for k,name in names.items():
            pid = store.ensure_player(db,"wepoker",name)
            db.execute("""INSERT INTO roster(hand_id,ordinal,player_id,observed_name,seat,dealt,stack_start)
                       VALUES(7,?,?,?,?,1,100)""",(int(k),pid,name,int(k)))
        for i,a in enumerate(proof["actions"]+[dict(player=1,kind="refund",amount=2)]):
            db.execute("""INSERT INTO events(hand_id,seq,roster_ordinal,street,kind,amount,raw_json,provenance)
                       VALUES(7,?,?,'preflop',?,?,'{}','imported')""",(i,a["player"],a["kind"],a["amount"]))

    def result(self):
        count = self.db.total_changes
        match = coverage263.lookup(self.db,self.video,self.state,self.g,self.index)
        self.assertEqual(count,self.db.total_changes)
        return match and match["status"]

    def test_verified_map_and_pending_redecode(self):
        self.db.execute("PRAGMA query_only=ON")
        self.assertEqual(coverage263.confirmed_parts(self.db,self.state),{7:self.raw["parts"]})
        self.assertEqual(self.result(),"duplicate")
        self.index["parts"][0]["id"] = 200
        self.g = dict(status="pending",number=1,start=4,end=11,parts=[200],digests=[store.digest("new")])
        self.assertEqual(self.result(),"duplicate")
        self.index["parts"][0]["dealer"] = 1
        self.assertEqual(self.result(),"blocked")
        self.index["parts"][0].update(dealer=3,board="2s,3s,4s")
        self.assertEqual(self.result(),"blocked")

    def test_reject_time_content_and_ledger_conflicts(self):
        self.state["frames_sha256"] = store.digest("other")
        self.assertEqual(self.result(),"blocked")
        with self.assertRaises(ValueError):
            coverage263.confirmed_parts(self.db,self.state)
        self.state["frames_sha256"] = self.raw["hashes"]["frames.jsonl"]
        self.db.execute("UPDATE hands SET content_hash='invalid'")
        self.assertEqual(self.result(),"blocked")
        self.db.execute("UPDATE hands SET content_hash=?",(store.digest(self.raw),))
        self.db.execute("UPDATE events SET amount=1 WHERE kind='refund'")
        self.assertEqual(self.result(),"blocked")

    def test_same_recording_partial_overlap_and_separate_hand(self):
        self.g["digests"] = [store.digest("second")]
        self.g.update(start=14,end=21)
        self.index.update(start=14,end=21)
        self.index["parts"][0].update(start=14,end=21)
        self.assertEqual(self.result(),"blocked")
        self.g["start"] = self.index["start"] = self.index["parts"][0]["start"] = 15
        self.assertIsNone(self.result())

    def test_live_receipt_overlap_blocks_even_when_movie_sha_differs(self):
        live = self.video.parent/"audit141"/"source.json"
        self.db.execute("UPDATE sources SET locator=?,sha256=?",(str(live),store.digest("manifest")))
        self.db.execute("UPDATE hands SET raw_json=?",
                        (store.json_text(dict(start=1,end_frame=3,receipt_frames=[4])),))
        self.assertEqual(self.result(),"blocked")
        self.db.execute("UPDATE hands SET raw_json=?",
                        (store.json_text(dict(start=12,end_frame=15)),))
        self.g["receipt"] = dict(frames=[12,13])
        self.assertEqual(self.result(),"blocked")

    def test_swapped_known_hashes_are_not_new_recognition(self):
        hashes = [store.digest("first"),store.digest("second")]
        self.raw["parts"] = [dict(fragment=1,main=[4,6],evidence_sha256=hashes[0]),
                             dict(fragment=2,main=[8,11],evidence_sha256=hashes[1])]
        self.db.execute("UPDATE hands SET raw_json=?,content_hash=?",
                        (store.json_text(self.raw),store.digest(self.raw)))
        self.index["parts"] = [dict(id=21,start=4,end=6,dealer=3,board=""),
                               dict(id=22,start=8,end=11,dealer=3,board="")]
        self.g.update(parts=[21,22],digests=hashes)
        self.assertEqual(self.result(),"duplicate")
        self.g["digests"] = hashes[::-1]
        self.assertEqual(self.result(),"blocked")

    def other_source(self):
        self.video = self.video.parent.parent/"other"/"video.mp4"
        self.state.update(video_sha256=store.digest("other"),frames_sha256=store.digest("other times"))

    def test_cross_source_empty_board_alias_and_new_walk(self):
        self.other_source()
        self.assertEqual(self.result(),"duplicate")
        store.confirm_alias(self.db,"wepoker","别名","甲","确认别名")
        self.g["roster"]["names"]["1"] = "别名"
        self.assertEqual(self.result(),"duplicate")
        self.g["stacks_before"][0] += 5
        self.assertEqual(self.result(),"blocked")
        self.g["stacks_before"][1] -= 5
        self.g["balances_after"][:2] = [111,91]
        self.assertIsNone(self.result())

    def test_cross_source_empty_board_conflicts(self):
        self.other_source()
        for key,value in (("winner",3),("pot",12),("net",4),("refund",1),("button",2)):
            original = self.g["review"][key]
            self.g["review"][key] = value
            with self.subTest(key=key):
                self.assertEqual(self.result(),"blocked")
            self.g["review"][key] = original
        self.g["validation"]["actions"][0]["amount"] += 1
        self.assertEqual(self.result(),"blocked")
        self.g["validation"]["actions"][0]["amount"] -= 1
        self.g["roster"]["names"]["3"] = "新玩家"
        self.assertEqual(self.result(),"blocked")
        self.assertIsNone(store.exact_player(self.db,"wepoker","新玩家"))
