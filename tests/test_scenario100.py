"""Independent factorial contrasts, tie preservation and production adoption."""

from contextlib import closing
from copy import deepcopy
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from coverage73 import classic
from poker_ai_pro.base73 import run
from poker_ai_pro.offline_review.training_capture import TrainingAdvice, display
from poker_ai_pro.offline_review.unified69 import estimate
from poker_ai_pro.scenario100 import decompose
from poker_ai_pro.verify81 import verify
from tests.spots55 import table
from tests.test_squid79 import closed
from tests.test_squid_ui79 import render


def pair(delta, *, size=False):
    # Columns are neutral, speed only, response only, both.
    base = dict(columns=[[1,1],[1,2],[.8,1],[.8,2]],
                actions=[["BET",10] if size else ["CHECK",0],["BET",20]],
                payoff=[[0,0,0,0],list(delta)])
    return decompose(base,0)


class Scenario100(TestCase):
    def test_independent_joint_and_required_interaction_are_distinct(self):
        for values, source, residual in [
                ((-5,-5,2,2),"response",0),
                ((-5,2,-5,2),"speed",0),
                ((-5,1,2,8),"either",0),
                ((-5,-2,-1,2),"joint_additive",0),
                ((-5,-2,-1,3),"joint_additive",1),
                ((-5,-3,-2,1),"interaction",1),
                ((-5,-5,-5,4),"interaction",9)]:
            with self.subTest(values=values):
                d = pair(values)
                self.assertEqual((d["switch"],d["primary"]),("action",source))
                row = next(r for r in d["conflicts"] if r["column"]==3)
                self.assertEqual(row["interaction"],residual)
                self.assertEqual((row["before"],row["after"]),(0,1))
                self.assertEqual(row["gap"],sum(row[k] for k in
                    ("neutral_delta","response","speed","interaction")))
        changed = pair((-5,-5,2,2),size=True)
        self.assertEqual((changed["switch"],changed["axes"]["response"]),("size","size"))
        self.assertIsNone(changed["axes"]["speed"])

    def test_tied_rows_and_beyond_three_candidates(self):
        self.assertEqual(pair((0,0,1,0))["common_leads"],[1])
        self.assertFalse(pair((0,0,1e-10,-1e-10))["sensitive"])
        d = pair((0,1,-1,0))
        self.assertEqual(d["primary"],"ties")
        self.assertEqual(d["neutral_leads"],[0,1])
        self.assertEqual({r["before"] for r in d["conflicts"]},{0,1})
        self.assertTrue(all(r["gap"]==1 and r["switch"]=="tie_split" for r in d["conflicts"]))
        # A surviving action type in ties must not be classified as an action switch.
        game = dict(columns=[[1,1],[.8,1]],actions=[
            ["CHECK",0],["BET",10],["BET",20],["BET",30],["ALL_IN",500]],
            payoff=[[5,2],[5,3],[1,1],[4,8],[3,8]])
        d = decompose(game,3)
        self.assertEqual(d["switch"],"size")
        self.assertEqual(d["columns"][1]["leads"],[3,4])
        self.assertEqual(d["policy"],dict(lead=3,switch="size",neutral_gap=1))
        self.assertEqual((d["conflicts"][0]["before"],d["conflicts"][0]["after"]),(1,3))
        game["payoff"][3][1] = 6
        self.assertEqual(decompose(game,4)["switch"],"action")

    def test_every_binary_ordering_is_tie_safe(self):
        for delta in product((-1,0,1), repeat=4):
            d = pair(delta)
            expected = [i for i,sign in enumerate((-1,1)) if all(sign*x>=0 for x in delta)]
            self.assertEqual(d["common_leads"],expected)
            self.assertEqual(d["sensitive"],not expected)
            for item in d["conflicts"]:
                sign = 1 if item["after"] == 1 else -1
                self.assertEqual(item["gap"],sign*delta[item["column"]])
                self.assertGreater(item["gap"],0)

    def test_only_physical_columns_are_compared_and_no_stale_stress_proof(self):
        record = table(2,"river")
        q = run(record, refine=False, samples=400, sampling_risk=True)
        q = json.loads(json.dumps(q))
        original = deepcopy(q)
        with patch("poker_ai_pro.solve73.solve",side_effect=AssertionError):
            report = verify(q, snapshot=record["input_snapshot"])
        self.assertEqual(q,original)
        d = report["scenario100"]
        self.assertEqual((d["scenario_count"],len(q["baseline"]["columns"])),(3,4))
        self.assertTrue(d["pressure"]["applied"])
        self.assertTrue(all(r["speed"]==1 for r in d["columns"]))
        self.assertTrue(all(not r["speed"] and not r["interaction"] for r in d["conflicts"]))
        self.assertEqual(d["policy"]["lead"],report["ev95"]["leader_policy"])
        for path in (("full_stress",1),("full_solution","policy",1),
                     ("original_solution","dual",0),("paired_se",2)):
            other = deepcopy(q)
            other["baseline"]["verify81"] = report
            obj = other["baseline"]["sampling_risk"]
            for key in path[:-1]:
                obj = obj[key]
            obj[path[-1]] += 1
            decision = estimate(other, display, require_verified=True)
            self.assertEqual(decision["status"],"verification_failed")
            self.assertFalse(decision["actions"])
            self.assertNotIn("scenario100",decision["verify81"])

    def test_real_estimate_log_and_immutable_input(self):
        record = classic("turn",3)
        q = run(record,refine=False,samples=20)
        q["baseline"]["verify81"] = dict(status="verified",scenario100=dict(primary="obsolete"))
        original = deepcopy(q)
        with closing(TrainingAdvice(evaluate_tree=lambda *a, **kw:q)) as advice, TemporaryDirectory() as tmp:
            text = render(advice,record)
            d = advice.decision["verify81"]["scenario100"]
            self.assertEqual(advice.decision["scenario_sensitive"],d["sensitive"])
            self.assertEqual(d["scenario_count"],9)
            self.assertIsNone(d["pressure"])
            self.assertNotEqual(d["primary"],"obsolete")
            self.assertEqual(text.count("模拟下注建议"),1)
            self.assertIn("情景分歧示例",advice.profile_text)
            self.assertIn("情景假设变化可能改变首选",text)
            for item in d["conflicts"]:
                j, a, b = (item[k] for k in ("column","before","after"))
                u, v = q["baseline"]["payoff"][a], q["baseline"]["payoff"][b]
                self.assertAlmostEqual(item["gap"],v[j]-u[j])
                self.assertAlmostEqual(item["interaction"],
                    (v[j]-u[j])-(v[3*(j//3)]-u[3*(j//3)])-(v[j%3]-u[j%3])+(v[0]-u[0]))
            path = Path(tmp)/"one.jsonl"
            advice.log_rendered(path,9,text)
            log = json.loads(path.read_bytes())
            self.assertEqual(log["decision"],advice.decision)
            self.assertEqual(log["baseline"]["verify81"]["scenario100"],d)
        self.assertEqual(q,original)

    def test_no_scenario_claim_for_enumeration_or_blocked(self):
        r = closed(True)
        self.assertNotIn("scenario100",verify(run(r)))
        r["input_snapshot"]["state"]["squid_owners"] = None
        self.assertNotIn("scenario100",verify(run(r)))

