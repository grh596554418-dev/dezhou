from contextlib import closing
import json
from poker_ai_pro.history import store
from poker_ai_pro.offline_review import dedup143,receipt142
from tests.test_live141 import Fixture


class Dedup143(Fixture):
    def test_retries_and_reencoded_session_only_one_hand(self):
        one=self.start()
        self.assertEqual(self.play(one)["inserted"],1)
        task=next(one.folder.glob("ready-*.json"))
        for _ in range(2):
            self.assertEqual(receipt142.commit(one.folder,task,self.history)["skipped"],1)
        self.assertEqual(self.play(self.start("other"))["skipped"],1)
        with closing(store.connect(self.history,read_only=True)) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM hands").fetchone()[0],1)
            self.assertEqual(db.execute("SELECT count(*) FROM audits WHERE code='live143_duplicate'").fetchone()[0],2)

    def test_distinct_timeline_and_same_players_are_not_duplicates(self):
        worker=self.start()
        self.play(worker)
        with closing(store.connect(worker.archive.db,read_only=True)) as source,store.transaction(self.history) as db:
            hand=dict(source.execute("SELECT * FROM hands").fetchone())
            raw=json.loads(hand["raw_json"])
            raw.update(start=12,end_frame=15,receipt_frames=[15,16])
            hand.update(raw_json=json.dumps(raw),content_hash=store.digest(raw),external_key="second")
            self.assertFalse(dedup143.duplicate(source,db,hand,worker.archive.sha256))

    def test_changed_settlement_is_not_silently_counted_or_merged(self):
        self.play(self.start())
        with store.transaction(self.history) as db:
            db.execute("UPDATE hands SET settlement_json=json_set(settlement_json,'$.pot',1)")
        result=self.play(self.start("second"))
        self.assertEqual((result["inserted"],result["skipped"],result["pending"]),(0,0,1))
