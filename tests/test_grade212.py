from argparse import Namespace
from copy import deepcopy
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch

from poker_ai_pro.offline_review import grade212, panel
from tests.test_unified69 import test_case as fixture


def simulation():
    return dict(status="ready", source="estimate", level="B", actions=[dict(action="CALL",target=12)],
                text="模拟下注建议", verify81={"status":"verified"})


def robust():
    return dict(simulation(),kind="robust",scenario211=dict(
        complete=True,verified=True,unanimous=True,significant=True))


class Grade212(TestCase):
    def test_model_label_is_separate_from_grade_in_view_only(self):
        original = "模拟下注建议 · 高度不确定 | B 受限矩阵 · 已复核\n首选 弃牌"
        decision = dict(simulation(),text=original)
        self.assertEqual(grade212.classify(decision)["grade"],"C")
        self.assertEqual(grade212.display_text(original),
                         "模拟下注建议 · 高度不确定 | 受限矩阵模型 · 已复核\n首选 弃牌")
        self.assertEqual(decision["text"],original)
        self.assertIn("建议等级",grade212.MODEL_NOTE)
        self.assertEqual(grade212.display_text("C 条件 EV 估算"),"条件 EV 模型")
        self.assertEqual(grade212.display_text("正式策略 | A 精确策略已匹配"),"正式策略 | A 精确策略已匹配")

    def test_exact_formal_only(self):
        exact = dict(status="ready",source="formal",level="A",exact_bundle="matched",
                     method="verified_solver",theory81={"kind":"exact"},actions=[{"action":"FOLD"}])
        self.assertEqual(grade212.classify(exact)["grade"],"A")
        for field in ("source","method","level","exact_bundle","theory81","status","actions"):
            self.assertEqual(grade212.classify(dict(exact,**{field:None}))["grade"],"D")

    def test_estimate_needs_complete_scenario_proof_for_grade_b(self):
        decision = robust()
        before = deepcopy(decision)
        self.assertEqual(grade212.classify(decision)["grade"],"B")
        self.assertEqual(decision,before)
        self.assertEqual(grade212.classify(simulation())["kind"],"simulation")
        for name in decision["scenario211"]:
            damaged = deepcopy(decision)
            damaged["scenario211"][name] = False
            self.assertEqual(grade212.classify(damaged)["grade"],"C")
        decision["verify81"]["status"] = "rejected"
        self.assertEqual(grade212.classify(decision)["grade"],"D")

    def test_conditional_text_never_counts_as_a_decision(self):
        hint = dict(status="hint",source="simulation",kind="conditional",
                    actions=[],scenario211=dict(cases=[{"label":"case1"}]))
        info = grade212.classify(hint)
        self.assertEqual((info["grade"],info["kind"],info["ready"]),("C","hint",False))
        for status in ("pending","missing","missing_total","waiting","expired","verification_failed"):
            self.assertEqual(grade212.classify(dict(robust(),status=status))["grade"],"D")

    @skipUnless(os.environ.get("POKER_TEST_TK")=="1","hidden Tk")
    def test_hidden_window_grade_layout_expiry_and_log(self):
        import tkinter as tk
        root = tk.Tk()
        root.withdraw()
        args = Namespace(demo=True,ldplayer=True,ldplayer_training=True,blinds="3/6",game="classic-squid")
        with patch.object(panel,"source_frames",return_value=(x for x in ())):
            view = panel.Panel(root,args,None,None)
        self.addCleanup(view.close)
        for width in (900,1024,1180):
            view.resize_advice(SimpleNamespace(width=width))
            for label in grade212.LABELS.values():
                grade212.show(view.advice_grade212,dict(grade=label[0],label=label))
                root.update_idletasks()
                self.assertLessEqual(view.advice_grade212.winfo_reqwidth()+10+
                                     view.bundle_line212.winfo_reqwidth(),width-20)
        with TemporaryDirectory() as temp:
            path = Path(temp)/"log.jsonl"
            view.g54.strategy = object()
            view.training_result = fixture()
            view.show_training_frame(11,path,perf_counter_ns()+1_000_000_000)
            record = json.loads(path.read_bytes())
            self.assertEqual(record["decision"]["text"],view.training_text.cget("text"))
            self.assertEqual(record["latency80"]["grade212"]["label"],view.advice_grade212.cget("text"))
            view.clear_training()
            self.assertEqual(view.advice_grade212.cget("text"),grade212.LABELS["unknown"])
