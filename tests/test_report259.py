import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from poker_ai_pro import (batch115 as batch, dynamic252, random124, report259, leaks256,
                          drills254, scenarios254)


class Report259(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.run = self.root/"run"
        self.run.mkdir()
        self.out = self.root/"output"

    def test_cash_duplicate_summary_and_invalid_file(self):
        result = random124.play(259,samples=4,checkpoint=self.run/"hands-0",ledger=self.root/"ledger")
        batch.publish(self.run/"probe-0.json",result)
        batch.publish(self.run/"duplicate.json",result)
        (self.run/"corrupt.json").write_text("bad",encoding="utf8")
        def snapshot():
            return {p:p.read_bytes() for p in self.run.rglob("*") if p.is_file()}
        before = snapshot()
        report = report259.run(self.run,output=self.out)
        self.assertEqual(before,snapshot())
        data = json.loads(Path(report["json"]).read_text(encoding="utf8"))
        text = Path(report["markdown"]).read_text(encoding="utf-8-sig")
        self.assertEqual(text,report259.render(data))
        self.assertEqual(text.count("## "),14)
        self.assertEqual([s["title"] for s in data["sections"]],list(report259.TITLES))
        counts = data["sections"][12]["data"]["counts"]
        self.assertEqual((counts["verified_hands"],counts["duplicates"],counts["invalid"]),(1,1,1))
        line, = data["sections"][1]["data"].values()
        self.assertEqual(line["complete"],1)
        self.assertEqual(line["net_bb"],result["units"][0]["net"]/6)

    def test_omit_unpaid_round_split_holdout(self):
        for stream in ("train","holdout"):
            dynamic252.run(12,1,checkpoint=self.run/stream,mode="short",engine=True,
                           limit=1,samples=4,stream=stream)
        r = report259.build(self.run)
        rows = r["sections"][2]["data"]
        self.assertEqual(len(rows),2)
        self.assertEqual({g.split(" · ")[0] for g in rows},{"训练","独立留出"})
        for x in rows.values():
            self.assertEqual(x["pending"],1)
            self.assertNotIn("net_bb",x)

    def test_empty_interrupted_run_legacy_and_scan(self):
        batch.publish(self.run/"summary.json",dict(mode="normal",cycles=0,status="用户中断",tracks={}))
        batch.publish(self.run/"legacy.json",dict(units=[dict(games=[dict(chips=42)])],mean_bb=7))
        r = report259.build(self.run)
        self.assertIn("用户中断",report259.render(r))
        self.assertFalse(r["sections"][1]["data"])
        self.assertEqual(r["sections"][12]["data"]["legacy"][0]["hands"],1)
        file = self.run/"scan.json"
        batch.publish(file,dict(schema=256,groups=dict(training=leaks256.analyze([dict(ref="probe",error="非法动作")]))))
        r = report259.run(file,output=self.out)
        self.assertEqual(r["sections"][10]["data"][0]["grade"],"confirmed")

    def test_drill_not_income_and_partial_comparison(self):
        scene = scenarios254.generate(260,2,scenario="river_value")
        batch.publish(self.run/"case-0.json",dict(case=scene,decision=drills254.decide(scene,samples=4)))
        stats = dict(planned=1,complete=0,mean_bb=None,interval=None,old={},new={})
        batch.publish(self.run/"train-result.json",dict(split="train",rows_sha256="test",
                      reasons=["未完成配对"],modes=dict(normal=stats)))
        r = report259.build(self.run)
        self.assertEqual(r["sections"][0]["data"]["drills"],1)
        self.assertFalse(r["sections"][2]["data"])
        self.assertTrue(r["sections"][4]["data"])
        self.assertIsNone(r["sections"][13]["data"][0]["accepted"])
