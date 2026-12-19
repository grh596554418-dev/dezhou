import json
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Box
from unittest import TestCase
from unittest.mock import patch
from poker_ai_pro import base73
from poker_ai_pro.offline_review import impact148
from poker_ai_pro.offline_review.training_capture import TrainingAdvice
from tests.spots55 import table
from tests.test_tree77 import history_db
from tests.test_ui77 import fixture,sample


class Impact148(TestCase):
    def test_fold_threshold_and_unselected_check(self):
        data=fixture(sample())
        book={}
        for choice in ("CHECK_FREE","CHECK"):
            impact148.measure(book,"example",(choice,0),.30,.20,.45,.4)
        impact148.bind(data["history_responses"],book)
        r=impact148.usage(data,("CHECK_FREE",0))
        self.assertEqual((r["included"],r["comparison_only"],r["lead"]),(1,1,1))
        self.assertEqual((r["changes"],r["personal_changes"]),(1,1))
        self.assertAlmostEqual(r["personal_delta"],.25)
        self.assertAlmostEqual(r["group_delta"],-.1)

    def test_measurement_preserves_seeded_actions(self):
        record=table(3,"preflop")
        with closing(history_db(record)) as db:
            snap=Box(db=db,cutoff="2026-01-05T00:00:00Z",metadata=lambda:{})
            def run():
                return base73.run(record,history_db="stub",profile_snapshot=snap,samples=80,refine=False)
            actual=run()
            with patch.object(impact148,"measure",return_value=None):
                control=run()
            self.assertEqual(actual["actions"],control["actions"])
            self.assertTrue(impact148.usage(actual,None)["personal"])

    def test_real_training_log_only_once(self):
        record=table(3,"preflop")
        record["ledger_status"]="READY"
        with (closing(history_db(record)) as db,TemporaryDirectory() as folder,
              closing(TrainingAdvice(clock=lambda:1)) as worker):
            snap=Box(db=db,key="synthetic",metadata=lambda:dict(cutoff="2026-01-01T00:00:00Z",audit_revision=[1,1]))
            for _ in range(2):
                worker.update(record,history_db="stub",profile_snapshot=snap)
                if worker.pending:
                    worker.job.result(timeout=30)
            path=Path(folder)/"training_advice.jsonl"
            worker.log_rendered(path,2)
            worker.log_rendered(path,3)
            output=json.loads(path.with_name("profile148.jsonl").read_text(encoding="utf8"))
            self.assertGreater(output["usage"]["personal_delta"],0)
            self.assertIn("平均弃牌概率变化",worker.profile_text)
            self.assertNotIn("player_id",json.dumps(output))
            self.assertNotIn("target_name",json.dumps(output))
