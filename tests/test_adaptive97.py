"""Independent tests of the finite inspection schedule and live training entry."""
from contextlib import closing
from itertools import count
import json
from math import sqrt
from pathlib import Path
from statistics import stdev
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from poker_ai_pro.adaptive97 import Schedule, grid
from poker_ai_pro.base73 import run
from poker_ai_pro.offline_review.training_capture import TrainingAdvice, display
from poker_ai_pro.offline_review.unified69 import estimate
from poker_ai_pro.sampling76 import GROUP, Grouped
from poker_ai_pro.verify81 import verify
from tests.spots55 import table
from tests.test_squid79 import closed


def simulate(gap, cap=1600, spread=1., valid=True):
    choices = [("FOLD", 0), ("CALL", 12)]
    plan, paired = Schedule(choices, cap), Grouped(choices)
    totals = {c:[0., 0.] for c in choices}
    while plan.next:
        while paired.draws < plan.next:
            common = 1000 * (-1) ** paired.draws
            diff = gap + spread * (-1) ** paired.n
            paired.add((common, common + diff))
            totals[choices[0]][0] += common
            totals[choices[1]][0] += common + diff
        result = plan.inspect(paired, totals, valid)
    return result["adaptive97"]


class Schedule97(TestCase):
    def test_predeclared_looks_and_independent_group_errors(self):
        d = simulate(.59)
        self.assertEqual([v["samples"] for v in d["trace"]], [400,600])
        self.assertEqual(d["reason"], "separated")
        self.assertEqual(d["leader"], ["CALL",12])
        self.assertEqual(d["groups"]*d["group_size"], d["samples"])
        self.assertAlmostEqual(d["alpha_per_pair_look"]*d["pairs"]*len(d["grid"]), .05)
        c = d["closest"]
        self.assertAlmostEqual(c["se"], stdev([-1.,1.]*15)/sqrt(30))
        self.assertAlmostEqual(c["delta"], .59)
        self.assertAlmostEqual(c["low"], .59 - c["se"] * d["trace"][-1]["critical"])
        self.assertGreater(c["low"], 0)
        self.assertGreater(d["trace"][0]["critical"], d["trace"][-1]["critical"])

    def test_costly_extension_requires_a_plausible_crossing(self):
        clear, near, tied = simulate(3.), simulate(.315), simulate(0.)
        self.assertEqual((clear["samples"],clear["extra"]),(400,0))
        self.assertEqual([x["samples"] for x in near["trace"]], [400,1200,1600])
        self.assertEqual(near["reason"],"separated")
        self.assertEqual((tied["samples"],tied["reason"]),(1200,"unresolved"))
        self.assertTrue(tied["overlap"])
        self.assertTrue(simulate(3.,spread=0.)["overlap"])
        missing = simulate(0., valid=False)
        self.assertEqual((missing["samples"],missing["reason"],missing["overlap"]),
                         (400,"missing_total",None))

    def test_custom_hard_limits_and_off_grid_inspection(self):
        for cap in (400,420,600,780,1000,1200):
            d = simulate(0.,cap=cap)
            self.assertEqual((d["samples"],d["reason"]),(cap,"sample_cap"))
            self.assertTrue(all(v["samples"] in grid(cap) for v in d["trace"]))
        for invalid in (0,True,399,401,600.,30020):
            with self.assertRaises(ValueError):
                grid(invalid)
        choices = [("FOLD",0), ("CALL",12)]
        with self.assertRaises(ValueError):
            Schedule(choices).inspect(Grouped(choices), {})

    def test_check_variants_are_one_display_action_and_all_pairs_budgeted(self):
        choices = [("CHECK",0), ("BET",12), ("CHECK_FREE",0)]
        totals = {c:[0., 0.] for c in choices}
        grouped = Grouped(choices)
        for _ in range(400):
            values = (2., (-1)**grouped.n, 3.)
            grouped.add(values)
            for key, value in zip(choices, values):
                totals[key][0] += value
        report = Schedule(choices).inspect(grouped,totals)
        d = report["adaptive97"]
        self.assertEqual(report["leader"], 2)
        self.assertEqual(d["leader"], ["CHECK",0])
        self.assertEqual(d["closest"]["action"], ["BET",12])
        self.assertEqual((d["pairs"],len(d["comparisons"])), (3,1))
        self.assertAlmostEqual(d["alpha_per_pair_look"]*3*len(d["grid"]), .05)


class Training97(TestCase):
    def test_fixed_replay_and_clock_independence(self):
        record = table(4,"flop")
        def job(tick):
            with patch("poker_ai_pro.g54_offline_tree.perf_counter",side_effect=count(0,tick)):
                return run(record,adaptive_cap=620,seed=79)
        q = job(0.)
        slow = job(20.)
        self.assertEqual(q["baseline"],slow["baseline"])
        self.assertEqual(q["paired71"],slow["paired71"])
        self.assertLessEqual(q["samples"],620)
        fixed = run(record,refine=False,sampling_risk=True,samples=q["samples"],seed=79)
        self.assertNotIn("adaptive97",fixed["paired71"])
        self.assertEqual(q["actions"],fixed["actions"])
        self.assertEqual(q["baseline"]["payoff"],fixed["baseline"]["payoff"])
        self.assertEqual(verify(q,require_baseline=True,snapshot=record["input_snapshot"])["status"],"verified")
        self.assertNotIn("paired71",run(closed(True)))
        with self.assertRaises(ValueError):
            run(record,refine=False,samples=600,adaptive_cap=600)

    def test_training_controller_estimate_and_json_share_the_same_trace(self):
        record = table(2,"river")
        record["ledger_status"] = "READY"
        with closing(TrainingAdvice(clock=lambda:0.)) as advice, TemporaryDirectory() as tmp:
            text = advice.update(record)
            if advice.pending:
                advice.job.result(timeout=30)
                text = advice.update(record)
            q, _ = advice.rendered
            decision = estimate(q,display,require_verified=True)
            self.assertEqual(text,decision["text"])
            d = q["paired71"]["adaptive97"]
            self.assertEqual(decision["sampling_overlap"],d["overlap"])
            self.assertIn("中性 EV 差",text)
            path = Path(tmp)/"trial.jsonl"
            advice.log_rendered(path,1,text)
            row = json.loads(path.read_bytes())
            self.assertEqual(row["sampling"]["adaptive97"],d)
            self.assertEqual(row["baseline"],q["baseline"])
            self.assertEqual(row["baseline"]["sampling"]["adaptive97"]["trace"],d["trace"])
