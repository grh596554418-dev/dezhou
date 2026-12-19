"""The squid page follows the same ranked action, snapshot and expiry as the advice."""
from contextlib import closing
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from coverage73 import classic, small
from poker_ai_pro.base73 import run
from poker_ai_pro.offline_review import profile77, squid_ui79
from poker_ai_pro.offline_review.training_capture import TrainingAdvice, display
from poker_ai_pro.offline_review.unified69 import estimate, ranked
from tests.spots55 import table
from tests.test_squid79 import closed


def render(controller, record):
    record["ledger_status"]="READY"
    text=controller.update(record)
    if controller.pending:
        controller.job.result(timeout=10)
        text=controller.update(record)
    return text


class SquidUI79(TestCase):
    def test_previous_commitment_is_not_an_action_amount(self):
        for kind,label in (("CHECK","过牌"),("FOLD","弃牌")):
            self.assertEqual(squid_ui79._action(dict(plan=kind,action=kind,target=6)),label)
        self.assertEqual(squid_ui79._action(dict(plan="CHECK_FREE",action="CHECK",target=6)),"过牌后不再投入")


    def test_single_advice_and_expansion_use_robust_leader(self):
        record=classic("flop",2)
        q=run(record,refine=False,samples=20)
        audit=q["baseline"]["squid79"]
        # Deliberately make the displayed strategy differ from the neutral leader.
        index=next(i for i,row in enumerate(audit["rows"])
                   if i!=audit["total_lead"] and abs(row["delta"][0])>.1)
        for i,row in enumerate(q["actions"]):
            row["policy_weight"]=float(i==index)
        row=q["actions"][index]
        info=audit["rows"][index]
        original=deepcopy(q)
        decision=estimate(q,display)
        self.assertEqual(q,original)
        text=decision["text"]
        self.assertEqual(text.count("模拟下注建议"),1)
        self.assertEqual(text.splitlines()[1].count(" / "),3)
        self.assertIn(f"{row['total_ev']:+.1f}",text.splitlines()[1])
        self.assertIn(f"本手获鱼 {info['hero_award']:.1%}",text)
        self.assertIn(f"等速假设最终付款 {info['payer'][0]:.1%}",text)
        self.assertIn("鱿鱼剩5 · 已持 7/8/9",text)
        self.assertIn("详见策略依据",text)
        view=squid_ui79.build(q,row,record["input_snapshot"])
        self.assertEqual(view["lead_index"],index)
        for part in ("主池唯一赢家","边池不发","可抵消","牌池 EV","较常规过牌","不能作为加注额度",
                     f"合计 {row['total_ev']:+.1f}（已含鱿鱼）","付款概率指本方最终付款"):
            self.assertIn(part,view["detail"]+view["summary"])
        for j,label in enumerate(("等速","半速","双速")):
            self.assertIn(f"{label} · 付款 {info['payer'][j]:.1%}",view["detail"])

    def test_closed_royal_and_split_use_enumeration(self):
        with closing(TrainingAdvice(evaluate_tree=run)) as c:
            for royal in (True,False):
                text=render(c,closed(royal))
                self.assertIn("河牌范围枚举",text)
                self.assertIn("较弃牌 +324.0" if royal else "较弃牌 +162.0",text)
                self.assertIn("河牌按范围枚举 990",c.profile_text)
                self.assertIn("无后续对手响应",c.profile_text)
                self.assertIn("本手获鱼 100.0%" if royal else "主池平分 100.0%",c.profile_text+text)
                self.assertNotIn("0 次采样",text)

    def test_holder_and_log_then_missing_regular_and_expired(self):
        r=small(classic("turn",3))
        state=r["input_snapshot"]["state"]
        state["squid_owners"]=["absent","present"]+["absent"]*5+["present"]*2
        def engine(source,**options):
            return run(source,refine=False,samples=12)
        now=1
        with closing(TrainingAdvice(clock=lambda:now,evaluate_tree=engine)) as c, TemporaryDirectory() as tmp:
            text=render(c,r)
            self.assertIn("本方已持",text)
            self.assertIn("最终付款 0.0%",text)
            self.assertIn("共付 192（48 BB）",c.profile_text)
            self.assertIn("每名持有者收 24",c.profile_text)
            self.assertIn("已持座位 2/8/9",c.profile_text)
            self.assertIn("诈唬率未知",c.profile_text)
            path=Path(tmp)/"result.jsonl"
            c.log_rendered(path,42,text)
            event=json.loads(path.read_bytes())
            summary=event["squid_view79"]
            self.assertIn(summary["summary"],text)
            selected=event["baseline"]["squid79"]["rows"][summary["lead_index"]]
            self.assertEqual(selected["target"],event["decision"]["actions"][0]["target"])
            self.assertEqual(selected["delta"],[0.]*3)
            state["squid_remaining"]=None
            self.assertIn("无法比较总 EV",render(c,r))
            self.assertFalse(c.decision["actions"])
            self.assertEqual(c.profile_text,squid_ui79.MISSING)
            normal=table(2,"flop")
            self.assertNotIn("鱿鱼剩",render(c,normal)+c.profile_text)
            now=10
            self.assertIn("已过期",c.update(normal))
            self.assertEqual(c.profile_text,profile77.WAITING)

    def test_inconsistent_or_stale_evidence_never_becomes_advice(self):
        record=classic("turn",2)
        q=run(record,refine=False,samples=12)
        lead=ranked(q)[1][0]
        record["input_snapshot"]["state"]["squid_owners"]=["absent"]*9
        self.assertFalse(squid_ui79.build(q,lead,record["input_snapshot"])["valid"])
        with closing(TrainingAdvice(evaluate_tree=lambda *a,**kw:q)) as c:
            self.assertIn("无法比较",render(c,record))
            self.assertEqual(c.profile_text,squid_ui79.MISSING)
        for field,value in (("remaining",1),("rows",[]),("included_in_total",False)):
            tmp=deepcopy(q)
            tmp["baseline"]["squid79"][field]=value
            self.assertEqual(estimate(tmp,display)["status"],"missing_total")
            self.assertNotIn("首选",display(tmp))

