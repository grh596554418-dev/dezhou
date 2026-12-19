from copy import deepcopy
from unittest import TestCase

from coverage73 import classic
from poker_ai_pro.base73 import run
from poker_ai_pro.offline_review.stability110 import analyze
from poker_ai_pro.offline_review.training_capture import display
from poker_ai_pro.offline_review.unified69 import estimate
from poker_ai_pro.sampling76 import Grouped
from tests.spots55 import table
from tests.test_squid79 import closed


def example(gap,noise):
    plans=(("CHECK",0),("BET",36),("CHECK_FREE",0))
    sample=Grouped(plans)
    for i in range(400):
        sample.add((-2.,gap+(-noise if (i//20)%2 else noise),0.))
    totals={p:[x*400,0.] for p,x in zip(plans,(-2.,gap,0.))}
    report=sample.inspect(totals,0.,fixed=True)
    report["plans"]=plans
    data=dict(samples=400,paired71=report,
              baseline=dict(method="restricted_maximin",payoff=[[0,0,-999],[gap,-3,999]]))
    rows=[dict(plan="CHECK_FREE",target=0,total_ev=0.),dict(plan="BET",target=36,total_ev=gap)]
    scenario=dict(columns=[dict(odds=o,speed=1) for o in (1,.8)],sensitive=gap>0,
                  primary="response" if gap>0 else None)
    return data,rows,scenario


class ReviewStability(TestCase):
    def test_small_but_resolved_loss_and_model_split_are_separate(self):
        data,rows,scenario=example(.25,.01)
        result=analyze(data,rows,0,scenario)
        s=result["sampling"]
        self.assertEqual(s["status"],"behind")
        self.assertEqual(s["scale"],"below_one_chip")
        self.assertEqual(len(s["comparisons"]),1)
        self.assertAlmostEqual(s["comparisons"][0]["delta"],.25)
        self.assertTrue(result["model"]["disagreement"])
        # Ignore the large appended stress and the rejected ordinary CHECK.
        self.assertEqual(result["model"]["worst"]["gap"],.25)
        self.assertEqual(analyze(data,rows,1,scenario)["sampling"]["status"],"ahead")

    def test_uncertain_large_observed_gap_and_near_equal_pair(self):
        for gap,noise,status,scale in [
                (2.,.1,"behind","at_least_one_chip"),(2.,8.,"overlap","crosses_one_chip"),
                (0.,.01,"overlap","below_one_chip"),(0.,0.,"no_variation","unknown")]:
            data,rows,scenario=example(gap,noise)
            result=analyze(data,rows,0,scenario)
            self.assertEqual((result["sampling"]["status"],result["sampling"]["scale"]),(status,scale))
            if not noise:
                self.assertIsNone(result["sampling"]["high"])
            if not gap:
                self.assertFalse(result["model"]["disagreement"])

    def test_missing_or_unreconciled_pairs_are_not_evidence(self):
        data,rows,scenario=example(.25,.03)
        data["paired71"]["pairs"][-1]["se"]=0.
        self.assertEqual(analyze(data,rows,0,scenario)["sampling"]["status"],"inconsistent")
        del data["paired71"]
        self.assertEqual(analyze(data,rows,0,scenario)["sampling"]["status"],"unavailable")

    def test_adaptive_integration_uses_adjusted_critical_and_preserves_ranking(self):
        record=table(3,"turn")
        data=run(record,adaptive_cap=600)
        original=deepcopy(data)
        decision=estimate(data,display,require_verified=True,snapshot=record["input_snapshot"])
        report=decision["ev95"]["stability110"]
        self.assertEqual(report["lead"],decision["ev95"]["leader_policy"])
        self.assertEqual(data,original)
        pairs=data["paired71"]
        self.assertAlmostEqual(report["sampling"]["critical"],pairs["adaptive97"]["trace"][-1]["critical"])
        self.assertEqual(len(report["sampling"]["comparisons"]),len(data["actions"])-1)
        self.assertIn("配对示例",decision["ev95"]["detail"])
        data["paired71"]["adaptive97"]["trace"][-1]["critical"]=0.
        after=estimate(data,display,require_verified=True,snapshot=record["input_snapshot"])
        self.assertEqual(after["actions"],decision["actions"])
        self.assertEqual(after["ev95"]["stability110"]["sampling"]["status"],"inconsistent")

    def test_verified_squid_and_enumeration(self):
        for record,options,status in ((classic("turn",3),dict(refine=False,samples=20),"unavailable"),
                                      (closed(False),{},"enumerated")):
            q=run(record,**options)
            decision=estimate(q,display,require_verified=True,snapshot=record["input_snapshot"])
            report=decision["ev95"]["stability110"]
            self.assertEqual(report["sampling"]["status"],status)
            self.assertIn("主选稳定性",decision["ev95"]["detail"])
            if status=="enumerated":
                self.assertIsNone(report["model"])
            else:
                self.assertEqual(report["model"]["columns"],len(q["baseline"]["columns"]))
