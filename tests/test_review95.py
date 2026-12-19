"""Independent recheck and display of neutral chip, total and decision leaders."""
from contextlib import closing
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from coverage73 import classic
from poker_ai_pro.base73 import run
from poker_ai_pro.offline_review.training_capture import TrainingAdvice, display
from poker_ai_pro.offline_review.unified69 import estimate
from tests.spots55 import table
from tests.test_squid79 import closed
from tests.test_squid_ui79 import render


class DecisionReview95(TestCase):
    def test_real_switch_uses_all_candidates_and_persists_the_adopted_choice(self):
        record = classic("turn",3)
        data = run(record,refine=False,samples=20)
        source = deepcopy(data)
        with closing(TrainingAdvice(evaluate_tree=lambda *a, **kw:data)) as advice, TemporaryDirectory() as folder:
            headline = render(advice, record)
            self.assertEqual(headline.count("模拟下注建议"),1)
            self.assertIn("经典鱿鱼",headline)
            self.assertIn("鱿鱼改变中性排序",headline)
            audit = advice.decision["ev95"]
            self.assertTrue(audit["changed"])
            self.assertTrue(audit["policy_changed"])
            self.assertEqual(len(audit["candidates"]),len(data["actions"]))
            leader = data["actions"][audit["leader_policy"]]
            for criterion, field in (("chip","chip_ev"),("total","total_ev")):
                best = max(r[field] for r in data["actions"])
                self.assertAlmostEqual(best,data["actions"][audit["leader_"+criterion]][field])
                self.assertAlmostEqual(best-leader[field],audit[criterion+"_gap"])
            self.assertEqual(advice.decision["actions"][0]["action"],leader["action"])
            self.assertEqual(advice.decision["actions"][0]["target"],leader["target"])
            for text in ("矩阵实际主选","中性总 EV 最高","纯筹码最高","实际收益仍有不确定性","已计入一次"):
                self.assertIn(text,advice.profile_text)
            path = Path(folder)/"result.jsonl"
            advice.log_rendered(path,9,headline)
            log = json.loads(path.read_bytes())
            self.assertEqual(log["ev95"]["candidates"],audit["candidates"])
            self.assertEqual(log["decision"],advice.decision)
            self.assertEqual(log["baseline"]["verify81"]["ev95"],advice.decision["verify81"]["ev95"])
        self.assertEqual(source,data)

    def test_standard_and_enumerated_cases_are_separate(self):
        for record in (table(3,"turn"),closed(True)):
            data = run(record) if record["input_snapshot"]["state"]["street"]=="river" else run(record,refine=False,samples=20)
            d = estimate(data,display,require_verified=True,snapshot=record["input_snapshot"])
            view = d["ev95"]
            if record["input_snapshot"]["replay"]["game"] == "standard":
                self.assertIn("普通局",d["text"])
                self.assertFalse(view["changed"])
                self.assertEqual(view["chip_leads"],view["total_leads"])
                self.assertNotIn("鱿鱼",view["detail"])
            else:
                self.assertIn("河牌枚举主选",view["detail"])
                self.assertNotIn("矩阵实际主选",view["detail"])

    def test_wrong_but_self_consistent_settlement_and_stale_job_fail_closed(self):
        current = table(2,"turn")
        other = table(3,"turn")
        stale = run(other,refine=False,samples=12)
        self.assertEqual(estimate(stale,display,require_verified=True)["status"],"ready")
        with (closing(TrainingAdvice()) as advice, TemporaryDirectory() as folder,
              patch.object(advice,"calculate",return_value=stale)):
            headline = render(advice,current)
            self.assertIn("复核失败",headline)
            self.assertEqual(advice.decision["actions"],[])
            self.assertNotIn("ev95",advice.decision)
            self.assertNotIn("矩阵实际主选",advice.profile_text)
            path = Path(folder)/"failed.jsonl"
            advice.log_rendered(path,4,headline)
            entry=json.loads(path.read_bytes())
            self.assertNotIn("ev95",entry)
            self.assertFalse(entry["actions"])
            self.assertNotIn("settlement95",entry["baseline"])
            self.assertEqual(entry["baseline"]["verify81"]["reason"],"settlement95")

    def test_recheck_job_after_completion_and_never_trust_cached_verification(self):
        record = table(3,"turn")
        record["ledger_status"] = "READY"
        data = run(record,refine=False,samples=20)
        with closing(TrainingAdvice()) as advice, patch.object(advice,"calculate",return_value=data):
            advice.update(record)
            job = advice.job.result(timeout=4)
            self.assertEqual(job["baseline"]["verify81"]["status"],"verified")
            job["baseline"]["input_sha256"] = "0"*64
            self.assertIn("复核失败",advice.update(record))
            self.assertFalse(advice.decision["actions"])
            self.assertNotIn("ev95",advice.decision)
