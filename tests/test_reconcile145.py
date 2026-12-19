from contextlib import closing
from unittest.mock import patch
from poker_ai_pro import batch115
from poker_ai_pro.history import store
from poker_ai_pro.offline_review import reconcile145 as api
from tests.test_live141 import Fixture


class Reconcile145(Fixture):
    def prepare(self,game="classic-squid"):
        self.w=self.start("stream",game)
        self.play(self.w)
        final=self.start("sealed",game)
        self.play(final)
        self.final=final.archive
        self.clock=final.scope.clock
        self.cfg=api.configure(self.w.video,self.final,self.history)

    def check(self,ids=(1,),opposite=()):
        result=api.reconcile(self.w.video,self.final,self.history,ids,lambda *a:None,self.cfg,opposite,self.clock)
        return batch115.read(result["reconciliation145"]["path"])

    def states(self):
        with closing(store.connect(self.history,read_only=True)) as db:
            return [r[0] for r in db.execute("SELECT review_status FROM hands")]

    def test_confirmed_once(self):
        self.prepare()
        first=self.check()
        self.assertEqual(first["confirmed"],1)
        self.assertEqual(first,self.check())
        self.assertEqual(self.states(),["verified"])

    def test_direct_evidence_without_repaired_route(self):
        self.prepare()
        with store.transaction(self.final.db) as db:
            db.execute("UPDATE hands SET raw_json=json_remove(raw_json,'$.proof93','$.capture93.room')")
        self.assertEqual(self.check()["confirmed"],1)

    def test_clock_conflict_rejected(self):
        self.prepare()
        self.clock[1]+=1
        self.assertEqual(self.check()["conflicts"],1)
        self.assertEqual(self.states(),["pending"])

    def test_different_button_isolated(self):
        self.prepare()
        with store.transaction(self.final.db) as db:
            db.execute("UPDATE hands SET button_seat=7")
        self.assertEqual(self.check()["conflicts"],1)
        self.assertEqual(self.states(),["pending"])

    def test_no_replay_match_not_reused(self):
        self.prepare()
        self.assertEqual(self.check([])["unmatched"],1)
        self.assertEqual(self.states(),["pending"])

    def test_standard_opposite(self):
        self.prepare("standard")
        self.assertEqual(self.check(opposite=[3])["conflicts"],1)
        self.assertEqual(self.states(),["pending"])

    def test_held_out_final_video_quarantined(self):
        self.prepare()
        with patch.object(api.response_models,"HELD_OUT_SOURCES",{self.final.sha256}):
            self.assertEqual(self.check()["conflicts"],1)
        self.assertEqual(self.states(),["pending"])
