"""One compact training summary and a read-only, expiring evidence page."""
import json
from contextlib import closing
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

from poker_ai_pro.offline_review import profile77
from poker_ai_pro.offline_review.panel import Panel
from poker_ai_pro.offline_review.training_capture import TrainingAdvice, display
from tests.spots55 import table
from tests.test_profiles77 import query, sample
from tests.test_tree77 import history_db


def fixture(history, player=1):
    _,_,row = query(history,player=player)
    row.update(seat=3,simulated_uses=29,action_uses=[
        dict(action="CHECK",target=0,uses=17,included=False),
        dict(action="CHECK_FREE",target=0,uses=12,included=True)])
    calibration = dict(cutoff="2026-12-14T00:00:00+08:00",street="flop",
        personal_uses=29 if row["personal_weight"] else 0,group_uses=29 if row["group_weight"] else 0,
        generic_uses=5,bluff=dict(rate=None,reason="action_only"))
    return dict(street="flop",actions=[dict(action="CHECK",target=0,total_ev=0.)],
        baseline=dict(calibration77=calibration),history_responses={"example":row},
        history_fallback="Original untranslated message",
        future72=dict(check_comparison=dict(selected="no_invest")))


class ProfilePresentation(TestCase):
    def test_selected_plan_and_hand_counts_are_not_summed(self):
        q = fixture(sample())
        q["history_responses"]["another"] = deepcopy(q["history_responses"]["example"])
        original = deepcopy(q)
        result = profile77.build(q)
        self.assertEqual(q,original)
        self.assertEqual(result["contexts"],2)
        self.assertEqual(len(result["summary"].splitlines()),1)
        for part in ("个人12次/12手","群体24次/24手","同筹码深度","首选分支"):
            self.assertIn(part,result["summary"])
        for part in ("首选分支 12次","未选过牌计划 17次","诈唬率未知","按手平均","留出 4手","净权重"):
            self.assertIn(part,result["detail"])
        text = display(q)
        self.assertNotIn(q["history_fallback"],text)
        self.assertEqual(text.count("模拟下注建议"),1)
        self.assertIn("详见画像依据",text)
        self.assertIn(result["summary"],text)

    def test_other_candidate_and_comparison_only_not_attributed_to_lead(self):
        q = fixture(sample())
        row = q["history_responses"]["example"]
        row["action_uses"][1]["action"] = "BET"
        self.assertIn("其他候选",profile77.build(q)["summary"])
        row["action_uses"][1]["included"] = False
        view = profile77.build(q)
        self.assertIn("未选过牌计划",view["summary"])
        self.assertNotIn("首选分支",view["summary"])

    def test_fallback_and_showdown_caveat(self):
        q = fixture(sample(),player=None)
        q["baseline"]["calibration77"]["bluff"] = dict(
            rate=None,reason="showdown_selection_bias",showdown_aggression_hands=3)
        q["ranges"] = {7:dict(calibrated_models={"vpip":{}},route=[])}
        view = profile77.build(q)
        self.assertIn("身份未确认",view["summary"])
        self.assertNotIn("个人0次",view["summary"])
        for part in ("诈唬率未知","亮牌样本有选择偏差","7号位（行动倾向）"):
            self.assertIn(part,view["detail"])
        records = sample()
        for row in records[-4:]:
            row["action"] = "call"
        self.assertIn("留出验证未改善",profile77.build(fixture(records))["summary"])
        self.assertIn("匹配手数不足",profile77.build(fixture(records[:-1]))["summary"])

    def test_missing_history_and_separate_enumeration(self):
        q = fixture([])
        q["history_responses"] = {}
        q["baseline"]["calibration77"]["fallback_reason"] = "no_history"
        self.assertIn("未接入历史库",display(q))
        self.assertIn("无后续对手响应",profile77.build(dict(enumeration=dict(enumerated_combos=990)))["detail"])

    def test_worker_log_and_clear_share_one_frozen_result(self):
        r = table(3,"preflop")
        r["ledger_status"] = "READY"
        meta = dict(cutoff="2026-01-01T00:00:00Z",audit_revision=[1,1])
        with (closing(history_db(r)) as db,closing(TrainingAdvice(clock=lambda:1)) as controller,
              TemporaryDirectory() as folder):
            snapshot = SimpleNamespace(db=db,key="test",metadata=lambda:meta)
            for _ in range(2):
                text = controller.update(r,history_db="test",profile_snapshot=snapshot)
                if controller.pending:
                    controller.job.result(timeout=20)
            self.assertEqual(controller.decision["source"],"estimate")
            self.assertIn("个人12次/12手",text)
            path = Path(folder)/"training.jsonl"
            controller.log_rendered(path,1,text)
            controller.log_rendered(path,2,text)
            entry = json.loads(path.read_bytes())
            self.assertEqual(entry["text"],text)
            self.assertIn(entry["profile77"]["summary"],text)
            self.assertGreater(entry["baseline"]["calibration77"]["personal_uses"],0)
            row = entry["history_responses"][entry["profile77"]["example_key"]]
            self.assertEqual(row["personal_validation"]["status"],"validated")
            self.assertIn("留出 4手",controller.profile_text)
            view = Panel.__new__(Panel)
            body = Mock()
            view.tabs = {"profiles77":body}
            view.training_advice = controller
            view.training_text = Mock()
            view.formal_timer = view.training_poll = view.training_timer = None
            view.refresh_profiles()
            view.refresh_profiles()
            body.insert.assert_called_once_with("1.0",controller.profile_text)
            view.clear_training()
            body.insert.assert_called_with("1.0",profile77.WAITING)
            self.assertEqual(controller.profile_text,profile77.WAITING)
