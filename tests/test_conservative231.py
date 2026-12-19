from dataclasses import asdict, replace
from unittest import TestCase
from tempfile import TemporaryDirectory
from pathlib import Path
import json
from poker_ai_pro.offline_review import conservative231 as c,grade212
from poker_ai_pro.offline_review.training_capture import TrainingAdvice
from poker_ai_pro.observation import Field
from tests.test_reveal208 import sample


class Conservative231(TestCase):
    def setUp(self):
        self.o,s=sample(3)
        self.o.fields["hero.to_act"]=Field(True,.99)
        self.s=replace(s,hero_to_act=True,actor=1)
        self.p=dict(game="classic-squid",rules_status="VERIFIED",source_sha256="a"*64,
                    frame=3,hand_id="a",dynamic164={"status":"verified"})
        self.r=dict(ledger_status="NOT_EXECUTED",input_snapshot=dict(state=asdict(self.s),replay=self.p),
                    failure_reason="('preflop:unmatched_active_action', 'action_not_closed')")

    def proof(self):
        return c.capture(self.r,self.s,self.o,set(range(1,10)))

    def test_training_and_log(self):
        adv=TrainingAdvice()
        self.addCleanup(adv.close)
        self.r["conservative231"]=self.proof()
        text=adv.update(self.r)
        self.assertIn("保守建议",text)
        self.assertIn("翻前行动记录不完整",text)
        self.assertEqual(grade212.classify(adv.decision)["kind"],"conservative")
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/"training_advice.jsonl"
            adv.log_rendered(path,3)
            self.assertEqual(json.loads(path.read_bytes())["metric"],"conservative")
        self.r["input_snapshot"]["state"]["actor"]=2
        adv.update(self.r)
        self.assertFalse(grade212.classify(adv.decision)["ready"])

    def test_veto_unverified_round_money_and_paid_actions(self):
        self.p["dynamic164"]["status"]="blocked"
        self.assertIsNone(self.proof())
        self.p["dynamic164"]["status"]="verified"
        self.o.fields["pot.total"]=Field(87,.99)
        self.assertIsNone(self.proof())
        self.o.fields["seat.2.bet"]=Field(6,.99)
        self.s=replace(self.s,pot=87,contributions=(0,6)+(0,)*7)
        self.assertIsNone(self.proof())

    def test_profile_fallback_only_active_unknown(self):
        self.p.update(participants215=dict(contenders=[1,3]),
                      history_evidence={str(i):dict(status="NO_MATCHING_GAME") for i in (2,3)})
        row=dict(source="estimate",status="ready",text="模拟",actions=[{"action":"CHECK"}])
        choice=c.annotate(row,self.p)
        self.assertEqual(choice["generic231"],["3"])
        self.assertIn("默认策略",choice["text"])
        self.assertEqual(row["actions"],choice["actions"])
