import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock
from poker_ai_pro.offline_review.training_capture import TrainingAdvice
from poker_ai_pro.offline_review.unified69 import formal


def test_case():
    result=json.loads(Path(__file__).with_name("offline_solver_fixture.json").read_bytes())["preflop"]
    result.update(ledger_status="READY",selected_action="CALL",selected_amount=30,
        final_decision=dict(decision_status="DECISION_READY",risk_status="FORMAL_ELIGIBLE",
                            data_class="VERIFIED",strategy_quality="EXACT_SOLVER",
                            recommended_action="CALL",recommended_amount={"target_amount":30}),
        legal_actions=[dict(action_type="CALL",min_amount=30,max_amount=30,target_amount=30,
                            step=1,legality_status="VERIFIED")])
    return result


class UnifiedTest(TestCase):
    def setUp(self):
        self.time=1
        self.record=test_case()
        self.engine=Mock(return_value=dict(actions=[dict(action="BET",target=t,chip_ev=t,total_ev=t)
                         for t in (6,12,24,36)],history_responses={},history_fallback="",profile_snapshot=None,ranges={}))
        self.c=TrainingAdvice(clock=lambda:self.time,evaluate_tree=self.engine)
        self.addCleanup(self.c.close)

    def test_verified_skips_estimate_expires_and_logs_once(self):
        for _ in range(2):
            self.assertIn("正式策略",self.c.update(self.record,formal_enabled=True))
        self.engine.assert_not_called()
        self.assertFalse(self.c.pending)
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/"test.jsonl"
            for i in range(2):self.c.log_rendered(path,i)
            event=json.loads(path.read_bytes())
            self.assertEqual(event["decision"]["source"],"formal")
            self.assertEqual(event["actions"],[dict(action="CALL",target=30)])
        self.time=10
        self.assertIn("已过期",self.c.update(self.record,formal_enabled=True))
        self.assertEqual(self.c.decision["actions"],[])
        self.assertFalse(self.c.pending)
        self.assertIsNone(self.c.rendered)

    def test_menu_and_enable_gate(self):
        self.assertIsNone(formal(self.record,False))
        for overrides in [dict(min_amount=31),dict(max_amount=29),dict(target_amount=31),
                          dict(step=0),dict(action_type="FOLD"),dict(legality_status="UNKNOWN")]:
            r=test_case()
            r["legal_actions"][0].update(overrides)
            self.assertIsNone(formal(r,True))
        self.record["selected_amount"]=30.
        self.assertIsNone(formal(self.record,True))

    def test_fallback_to_estimate_and_formal_transition(self):
        self.c.update(self.record)
        self.c.job.result(timeout=3)
        self.assertIn("估算",self.c.update(self.record))
        self.assertEqual([x["target"] for x in self.c.decision["actions"]],[36,24,12])
        self.assertIn("正式策略",self.c.update(self.record,formal_enabled=True))
        self.assertEqual(len(self.c.decision["actions"]),1)
        self.c.clear()
        self.assertIsNone(self.c.rendered)
        self.assertFalse(self.c.decision["actions"])

    def test_missing_squid_total_keeps_diagnostics_only(self):
        self.engine.return_value["actions"][0]["total_ev"]=None
        self.c.update(self.record)
        self.c.job.result(timeout=3)
        self.assertIn("无法比较",self.c.update(self.record))
        self.assertEqual(self.c.decision["actions"],[])
        self.assertIsNotNone(self.c.rendered)
        self.assertFalse(self.c.pending)

    def test_cross_hand_invalidates(self):
        self.c.update(self.record,formal_enabled=True)
        self.record["input_snapshot"]["state"]["hand_id"]="different"
        self.c.update(self.record,formal_enabled=True)
        self.assertEqual(self.c.decision["status"],"mismatch")
        self.assertIsNone(self.c.rendered)
