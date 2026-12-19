from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase

from poker_ai_pro.offline_review.coverage200 import main, replay_records, report


def row(index, **kwargs):
    return dict(dict(source="first", frame=index, capture_ns=100_000_000*index, hero_to_act=True,
                     hand_id="h1", street="flop", status="ready", kind="formal", advice="call"),
                **kwargs)


class Coverage200(TestCase):
    def test_explicit_boundaries_bridge_only_incomplete_identity(self):
        result = report([row(1),row(2,street=None,hand_id=None),row(3),row(4,street="turn"),
                         row(5,hand_id="h2",street="turn"),row(6,hero_to_act=False),
                         row(7,hand_id="h2"),row(10),row(1,source="second")])
        self.assertEqual(result["windows"][0]["frames"],3)
        self.assertEqual(result["summary"]["windows"],6)
        self.assertEqual(result["summary"]["hands"],3)
        self.assertEqual(result["summary"]["ready_hands"],3)

    def test_hints_unknowns_and_pending_are_not_advice(self):
        result = report([row(1,status="pending"),row(3,advice=" "),row(5,kind="hint"),
                         row(7,hand_id=None),row(9,kind="robust"),row(11,kind="simulation"),
                         row(13),row(15,kind="unclassified"),row(17,hero_to_act=1)])
        summary = result["summary"]
        self.assertEqual(summary["windows"],8)
        self.assertEqual([summary[k] for k in ("formal","robust","simulation","hint","unknown")],
                         [1,1,1,1,4])
        self.assertEqual(summary["ready"],3)
        self.assertEqual(summary["ready_hands"],1)
        self.assertIsNone(result["windows"][0]["first_advice_ms"])
        self.assertIsNone(report([])["summary"]["coverage"])

    def test_first_advice_and_strongest_grade_are_separate(self):
        window, = report([row(0,status="missing"),row(1,status="pending"),
                          row(2,kind="simulation",elapsed_ms=38),row(3)])["windows"]
        self.assertEqual(window["kind"],"formal")
        self.assertEqual(window["first_kind"],"simulation")
        self.assertEqual(window["first_ready_ms"],200)
        self.assertEqual(window["first_advice_ms"],238)
        self.assertEqual(window["reasons"],{"missing":1,"pending":1})

    def test_replay_keeps_unmatched_controls_and_rejects_bad_join(self):
        raw = [(NS(capture_ns=i*1000,fields={"hero.to_act":NS(value=i!=1)}),
                NS(hand_id="h1",street="turn",status="ok")) for i in range(3)]
        result = [2,"h1","turn","READY","node_missing",None,"ready","fold",None,None,.025]
        def run(rows):
            return report(replay_records(raw,[{},[],[],rows],source="s"))
        self.assertEqual(run([result])["summary"]["windows"],2)
        self.assertEqual(run([result])["summary"]["simulation"],1)
        self.assertEqual(run([result])["windows"][1]["first_advice_ms"],25)
        for grade in ("formal","robust","hint"):
            self.assertEqual(run([result+[grade]])["summary"][grade],1)
        blocked = result[:6]+["missing_total","缺少鱿鱼资格"]+result[8:]
        self.assertEqual(run([blocked])["windows"][1]["reasons"],{"缺少鱿鱼资格":1})
        with self.assertRaises(ValueError):
            run([result,result])
        with self.assertRaises(ValueError):
            run([[2,"other",*result[2:]]])

    def test_jsonl_and_invalid_order(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"records.jsonl"
            path.write_text(json.dumps(row(1))+"\n",encoding="utf8")
            out = StringIO()
            with redirect_stdout(out):
                main([str(path)])
            self.assertEqual(json.loads(out.getvalue()),report([row(1)]))
        for rows in ([row(1),row(1)],[row(2),row(3,capture_ns=0)],[row(1,elapsed_ms=-1)]):
            with self.assertRaises(ValueError):
                report(rows)
