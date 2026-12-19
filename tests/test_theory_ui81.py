"""Training consumes a checked result, never a cached verification claim."""
from contextlib import closing
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from coverage73 import classic
from poker_ai_pro.base73 import run
from poker_ai_pro.g54.p1_engine import _fingerprint
from poker_ai_pro.offline_review import profile77
from poker_ai_pro.offline_review.training_capture import TrainingAdvice, display
from poker_ai_pro.offline_review.unified69 import estimate
from tests.test_squid79 import closed
from tests.test_squid_ui79 import render
from tests.test_unified69 import test_case as short_formal


def matched():
    """Synthetic contract example only. No live strategy bundle is loaded."""
    result=short_formal()
    snap=result["input_snapshot"]
    replay=snap["replay"]
    replay.update(strategy_context_status="EXACT_FRAME_CONTEXT_SUPPLIED",data_class="VERIFIED")
    fields=dict(decision_id="decision81",state_version=snap["state"]["revision"],hand_id=replay["hand_id"])
    source="a"*64
    result.update(**fields,data_class="VERIFIED",strategy_version="fixture",
                  strategy=dict(source_type="VERIFIED",strategy_quality="EXACT_SOLVER",source_hash=source),
                  input_snapshot_hash=_fingerprint(snap))
    result["final_decision"].update(**fields,legal_actions=deepcopy(result["legal_actions"]),
        evidence=dict(input_snapshot_hash=result["input_snapshot_hash"],strategy_source_hash=source,
                      strategy_version=result["strategy_version"]))
    return result


class TheoryUI81(TestCase):
    def test_exact_requires_current_bound_frame_old_short_label_never_claims_a(self):
        engine=Mock()
        with closing(TrainingAdvice(evaluate_tree=engine)) as c:
            self.assertNotIn("精确策略已匹配",c.update(short_formal(),formal_enabled=True))
            self.assertNotEqual(c.decision["level"],"A")
            q=matched()
            self.assertIn("A 精确策略已匹配",c.update(q,formal_enabled=True))
            self.assertEqual(c.decision["exact_bundle"],"matched")
            self.assertIn("输入摘要",c.profile_text)
            for mutate in (lambda q:q["final_decision"].update(hand_id="stale"),
                           lambda q:q["input_snapshot"]["state"].update(pot=777),
                           lambda q:q["final_decision"].pop("evidence"),
                           lambda q:q["strategy"].update(source_hash="b"*64),
                           lambda q:q["input_snapshot"]["replay"].update(strategy_context_status="unmatched")):
                broken=matched()
                mutate(broken)
                self.assertIn("复核失败",c.update(broken,formal_enabled=True))
                self.assertEqual(c.decision["actions"],[])
                self.assertNotIn("已匹配",c.profile_text)
            engine.assert_not_called()

    def test_verified_matrix_and_rejected_tampering_clear_candidate_log_and_basis(self):
        record=classic("flop",2)
        q=run(record,refine=False,samples=18)
        original=deepcopy(q)
        with closing(TrainingAdvice(evaluate_tree=lambda *a,**k:q)) as c, TemporaryDirectory() as tmp:
            text=render(c,record)
            self.assertEqual(q,original)
            self.assertIn("B 受限矩阵",text)
            self.assertIn("已复核",text)
            self.assertIn("对偶间隙",c.profile_text)
            self.assertIn("正确率未知",c.profile_text)
            self.assertEqual(c.decision["verify81"]["scope"],"finite_game")
            self.assertEqual(c.rendered[0]["baseline"]["verify81"]["status"],"verified")
            path=Path(tmp)/"advice.jsonl"
            c.log_rendered(path,1,text)
            q["baseline"]["verify81"]=dict(status="verified")
            q["baseline"]["solution"]["dual"][0]=float("nan")
            self.assertEqual(estimate(q,display,require_verified=True)["status"],"verification_failed")
            self.assertIn("复核失败",display(q))
            record["input_snapshot"]["state"]["pot"]+=1
            text=render(c,record)
            self.assertIn("数值复核失败",text)
            self.assertNotIn("首选",text+c.profile_text)
            self.assertNotIn("已持座位",c.profile_text)
            self.assertFalse(c.decision["actions"])
            c.log_rendered(path,2,text)
            accepted,rejected=map(json.loads,path.read_bytes().splitlines())
            self.assertEqual(accepted["theory81"]["kind"],"restricted_maximin")
            self.assertEqual(rejected["actions"],[])
            self.assertEqual(rejected["baseline"]["verify81"]["reason"],"dual")
            self.assertNotIn("solution",rejected["baseline"])
            self.assertNotIn("profile77",rejected)
            json.dumps(rejected,allow_nan=False)
            c.clear()
            self.assertEqual(c.profile_text,profile77.WAITING)

    def test_recheck_after_worker_before_rendering(self):
        record=classic("river",3)
        record["ledger_status"]="READY"
        q=run(record,samples=20,refine=False)
        with closing(TrainingAdvice(evaluate_tree=lambda *a,**k:q)) as c:
            c.update(record)
            result=c.job.result(timeout=5)
            self.assertEqual(result["baseline"]["verify81"]["status"],"verified")
            del result["actions"][0]["policy_weight"]
            self.assertIn("复核失败",c.update(record))
            self.assertEqual(c.decision["actions"],[])
            self.assertEqual(c.decision["verify81"]["reason"],"policy_rows")

    def test_closed_river_and_missing_settlement_stay_distinct(self):
        record=closed(True)
        with closing(TrainingAdvice(evaluate_tree=run)) as c:
            text=render(c,record)
            self.assertIn("仅河牌范围枚举",text)
            self.assertNotIn("精确策略",text)
            self.assertEqual(c.decision["verify81"]["scope"],"weighted_river_showdown")
            self.assertIn("仅河牌范围枚举",c.profile_text)
            record["input_snapshot"]["state"]["squid_remaining"]=None
            self.assertIn("无法比较",render(c,record))
            self.assertFalse(c.decision["actions"])
            self.assertEqual(c.decision["theory81"]["kind"],"blocked")
            self.assertEqual(c.decision["verify81"]["reason"],"blocked")
            self.assertNotIn("990",c.profile_text)

    def test_conditional_fallback_keeps_estimates_separate(self):
        with patch("poker_ai_pro.solve73.solve",side_effect=ArithmeticError("bad")):
            q=run(classic("turn",3),refine=False,samples=14)
        result=estimate(q,display,require_verified=True)
        self.assertEqual(result["status"],"ready")
        self.assertEqual(result["level"],"C")
        self.assertEqual(result["verify81"]["status"],"skipped")
        self.assertEqual(result["theory81"]["kind"],"conditional_ev")
        self.assertNotIn("已复核",result["text"])
        self.assertNotIn("策略占比",result["text"])
        self.assertIn("条件 EV",result["text"])
        self.assertEqual(estimate({},display,require_verified=True)["status"],"verification_failed")
