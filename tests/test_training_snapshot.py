import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

from poker_ai_pro.offline_review.training_capture import TrainingAdvice


class TrainingSnapshotTest(TestCase):
    def test_worker_reads_frozen_snapshot_and_logs_only_rendered_rows(self):
        record=json.loads(Path(__file__).with_name("offline_solver_fixture.json").read_bytes())["preflop"]
        record["ledger_status"]="READY"
        db=sqlite3.connect(":memory:")
        db.execute("create table sample(value)")
        db.execute("insert into sample values (17)")
        db.commit()
        meta=dict(cutoff="2026-12-02T00:00:00+00:00",audit_revision=[1,1])
        snapshot=SimpleNamespace(db=db,key="hand",metadata=lambda:meta)
        def engine(record, *, samples, history_db, profile_snapshot):
            assert history_db=="history" and samples==400
            assert profile_snapshot.db.execute("select value from sample").fetchone()[0]==17
            return dict(actions=[dict(action="RAISE",target=t,chip_ev=t,total_ev=None)
                                 for t in (6,12,24,36)],profile_snapshot=profile_snapshot.metadata(),
                        history_responses={}, ranges={}, history_fallback="test")
        controller=TrainingAdvice(evaluate_tree=engine)
        try:
            with TemporaryDirectory() as tmp:
                path=Path(tmp)/"display.jsonl"
                controller.update(record,history_db="history",profile_snapshot=snapshot)
                controller.job.result(timeout=5)
                controller.log_rendered(path,1664)
                assert not path.exists()
                db.execute("update sample set value=99")
                db.commit()
                controller.clear()
                controller.update(record,history_db="history",profile_snapshot=snapshot)
                controller.job.result(timeout=5)
                controller.update(record,history_db="history",profile_snapshot=snapshot)
                controller.log_rendered(path,1664)
                controller.log_rendered(path,1665)
                event, = map(json.loads,path.read_text(encoding="utf8").splitlines())
                self.assertEqual([a["target"] for a in event["actions"]],[36,24,12])
                self.assertEqual(event["profile_snapshot"],meta)
        finally:
            controller.close()
            db.close()
