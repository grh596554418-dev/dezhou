"""Acceptance uses a fixed, aligned action denominator and measured display times."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from poker_ai_pro.offline_review.acceptance214 import compare, main


def row(i,kind="formal",**kw):
    stamp=i*100_000_000
    item=dict(frame=i,source="x",capture_ns=stamp,hero_to_act=True,hand_id=f"h{i}",street="turn",
              status="ready",kind=kind,advice="call",displayed_ns=stamp+1_000_000_000)
    item.update(kw)
    return item


def sample():
    return ([row(i) for i in range(14)]+[row(i,"robust") for i in range(14,17)]+
            [row(17,"simulation",reason_code="squid"),row(18,"hint",reason_code="continuity"),
             row(20,status="pending",reason_code="other",hand_id=None)])


class Acceptance214(TestCase):
    def test_strict_grades_and_unknown_hand_stay_in_denominator(self):
        items=sample()
        report=compare(items,items)
        self.assertTrue(report["passed"])
        side=report["candidate"]
        self.assertEqual(side["counts"],dict(A=14,B=3,simulation=1,hint=1,unknown=1))
        self.assertEqual(side["windows"],20)
        self.assertEqual(side["ab_windows"],17)
        self.assertEqual(side["unknown_hand_windows"],1)
        self.assertEqual(side["reference_coverage"],.90)
        self.assertEqual(side["metrics"]["continuity_block_rate"]["value"],.05)
        self.assertEqual(side["metrics"]["ab_coverage"]["gap"],0)
        items[13]=row(13,"robust")
        report=compare(items,items)
        self.assertFalse(report["passed"])
        self.assertAlmostEqual(report["candidate"]["metrics"]["a_coverage"]["gap"],.05)

    def test_older_qualified_windows_must_not_disappear_even_after_net_gain(self):
        previous=sample()
        updated=list(previous)
        updated[17]=row(17,"hint",reason_code="other")
        updated[18]=row(18)
        report=compare(previous,updated)
        self.assertTrue(report["candidate"]["targets_met"])
        self.assertFalse(report["passed"])
        self.assertEqual(report["lost_windows"][0]["first_frame"],17)
        updated[0]=row(0,"simulation",reason_code="other")
        self.assertEqual(len(compare(previous,updated)["lost_windows"]),2)

    def test_missing_or_slow_real_timing_and_missing_reason_fail_closed(self):
        for missing in (None,4_900_000_000):
            rows=sample()
            rows[0]=row(0,displayed_ns=missing,elapsed_ms=1)
            result=compare(rows,rows)
            self.assertFalse(result["passed"])
            metric=result["candidate"]["metrics"]["display_p95_ms"]
            self.assertEqual(metric["verified"],missing is not None)
        rows=sample()
        rows[19].pop("reason_code")
        report=compare(rows,rows)
        self.assertFalse(report["passed"])
        self.assertEqual(report["candidate"]["unclassified_windows"],1)
        self.assertFalse(compare([],[])["passed"])

    def test_latency_from_control_not_simulation_or_evaluation(self):
        rows=[row(1,"simulation"),row(2,hand_id="h1",displayed_ns=3_100_000_000)]
        report=compare(rows,rows)
        self.assertTrue(report["passed"])
        self.assertEqual(report["candidate"]["metrics"]["display_p95_ms"]["value"],3000)
        rows[1]["displayed_ns"]+=1
        self.assertFalse(compare(rows,rows)["passed"])

    def test_sources_and_every_control_and_boundary_are_aligned(self):
        old=[row(1),row(1,source="other")]
        self.assertEqual(len(compare(old,old)["by_source"]),2)
        with self.assertRaises(ValueError):
            compare(old,old[:1])
        for field,value in dict(source="bad",frame=2,capture_ns=1,hand_id="new",street="river",
                                hero_to_act=False,displayed_ns=1).items():
            with self.assertRaises(ValueError):
                compare(old,[dict(old[0],**{field:value}),old[1]])

    def test_cli_outputs_json_and_nonzero_for_unverified_results(self):
        root=Path(self.enterContext(TemporaryDirectory()))
        source=root/"run.jsonl"
        output=root/"report.json"
        source.write_text(json.dumps(row(1,displayed_ns=None))+"\n",encoding="utf-8")
        buf=StringIO()
        with redirect_stdout(buf):
            code=main([str(source),str(source),"--output",str(output)])
        self.assertEqual(code,1)
        self.assertEqual(json.loads(buf.getvalue()),json.loads(output.read_text(encoding="utf-8")))
        source.write_text("{}\n",encoding="utf-8")
        buf=StringIO()
        with redirect_stdout(buf):
            self.assertEqual(main([str(source),str(source)]),2)
        self.assertFalse(json.loads(buf.getvalue())["passed"])
