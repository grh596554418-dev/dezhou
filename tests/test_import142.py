from contextlib import closing
import json
from types import SimpleNamespace
from poker_ai_pro.history import store
from poker_ai_pro.offline_review.audit141 import interrupted
from poker_ai_pro.offline_review.receipt142 import commit
from tests.test_live141 import Fixture,push


class Import142(Fixture):
    def test_transaction_before_recording_stops(self):
        w=self.start()
        for i in range(6):
            push(w,i)
        w.worker.submit(lambda:None).result(timeout=10)
        self.assertEqual(w.snapshot()["inserted"],1)
        self.assertFalse(w.snapshot()["closed"])
        with closing(store.connect(self.history,read_only=True)) as db:
            row=db.execute("SELECT * FROM hands").fetchone()
            self.assertEqual((row["mode"],row["review_status"]),("classic_squid","verified"))
            self.assertEqual(db.execute("SELECT count(*) FROM preflop_opportunities").fetchone()[0],0)
            self.assertEqual(db.execute("PRAGMA foreign_key_check").fetchall(),[])

    def test_standard_declaration_and_blind_mismatch(self):
        w=self.start(game="standard")
        self.assertEqual(self.play(w)["inserted"],1)
        with closing(store.connect(self.history,read_only=True)) as db:
            raw=json.loads(db.execute("SELECT raw_json FROM hands").fetchone()[0])
            self.assertEqual(raw["game_basis142"],"explicit_panel_standard")
        other=self.start("other")
        other.blinds=[2,4]
        self.assertEqual(self.play(other)["pending"],1)

    def test_edited_ledger_or_wrong_destination_is_rejected(self):
        w=self.start()
        self.play(w)
        path=next(w.folder.glob("ready-*.json"))
        with self.assertRaises(ValueError):
            commit(w.folder,path,self.root/"other.sqlite")
        with store.transaction(w.archive.db) as db:
            db.execute("UPDATE roster SET observed_name='uncertain' WHERE ordinal=1")
        with self.assertRaises(ValueError):
            commit(w.folder,path,self.history)

    def test_recheck_rule_or_eligibility_conflict_stops_continuity(self):
        panel=SimpleNamespace(tracker=SimpleNamespace())
        state=SimpleNamespace(status="ok")
        self.assertFalse(interrupted(panel,state,None,False))
        panel._recheck138=True
        self.assertTrue(interrupted(panel,state,None,False))
        panel._recheck138=False
        for field in ("rules139","eligibility140"):
            setattr(panel.tracker,field,dict(status="conflict"))
            self.assertTrue(interrupted(panel,state,None,False))
            delattr(panel.tracker,field)
