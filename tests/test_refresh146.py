from types import SimpleNamespace as Box
from unittest.mock import Mock
from poker_ai_pro.offline_review.profiles146 import HistoryDirectory,advance,prepare
from poker_ai_pro.g54_conditioning import HandProfileSnapshot,history_by_id
from poker_ai_pro.live_g54 import LiveG54
from tests.test_live141 import Fixture
from tests import test_reconcile145 as cases


class Refresh146(Fixture):
    def test_directory_switch_on_next_hand_only(self):
        w=self.start()
        w.worker.submit(lambda:None).result()
        panel=Box(audit141=w,g54=Mock(),identities=Box(directory=HistoryDirectory(self.history)),
                  history_cache={1:True})
        a=Box(table_id=None,hand_id="a")
        self.assertTrue(advance(panel,a))
        self.assertEqual(panel.identities.directory.players[9][1],0)
        self.play(w)
        self.assertFalse(advance(panel,a))
        self.assertEqual(panel.identities.directory.players[9][1],0)
        self.assertTrue(advance(panel,Box(table_id=None,hand_id="b")))
        self.assertEqual(panel.identities.directory.players[9][1],1)
        self.assertEqual(w.snapshot()["adopted_revision"],2)
        self.assertEqual(panel.g54.reset_profiles.call_count,2)

    def test_inferred_labels_do_not_become_observed(self):
        w=self.start()
        self.play(w)
        obj=Box(game="classic-squid",blinds=(3,6),profile_snapshot=Box(db=None),
                history=self.history,boundary146=("a",))
        p=LiveG54._load_profiles(obj,(9,),"2100-01-01T00:00:00+00:00",None)
        self.assertEqual(p[9]["status"],"NO_PRIOR_PROVABLE_RECORDS")

    def test_synthetic_direct_actions_reach_next_snapshot_only(self):
        from poker_ai_pro.history.store import transaction
        snapshot=HandProfileSnapshot()
        cutoff="2100-01-01T00:00:00+00:00"
        snapshot.pin(self.history,("live",None,1),cutoff)
        w=self.start()
        self.play(w)
        # Positive control on synthetic DB only: fixture for direct action provenance.
        with transaction(self.history) as db:
            db.execute("UPDATE events SET provenance='imported' WHERE kind!='refund'")
        def check(hand):
            snapshot.pin(self.history,("live",None,hand),cutoff)
            return history_by_id(self.history,[9],(3,6,"classic_squid"),cutoff,None,
                                 connection=snapshot.db,sizing76=True)[9]["status"]
        self.assertEqual(check(1),"NO_PRIOR_PROVABLE_RECORDS")
        self.assertEqual(check(2),"PASSED_TO_ENGINE")
        snapshot.db.close()

    def test_replay_source_excludes_paired_stream_in_private_snapshot(self):
        cases.Reconcile145.prepare(self)
        cases.Reconcile145.check(self)
        snapshot=HandProfileSnapshot()
        snapshot.pin(self.history,(self.final.sha256,"t","h"),"2100-01-01T00:00:00+00:00")
        self.addCleanup(snapshot.db.close)
        self.assertEqual(snapshot.db.execute("SELECT COUNT(*) FROM profile_hands").fetchone()[0],0)
        self.assertEqual(cases.Reconcile145.states(self),["verified"])
