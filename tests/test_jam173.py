"""Independent arithmetic and end-to-end verification of paired deep pressure."""
from copy import deepcopy
import json
from math import sqrt
from statistics import stdev
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from poker_ai_pro import base73, jam173, verify81
from poker_ai_pro.offline_review.unified69 import estimate
from poker_ai_pro.sampling76 import Grouped
from tests.spots55 import table


def trial(call, jam, *, kind="ALL_IN", increase=591):
    plans = [("FOLD",0),("CALL",6),(kind,597)]
    matrix = [[0.]*3,[2.]*3,[6.,5.8,6.2]]
    paired = Grouped(plans)
    gaps = []
    for g in range(20):
        x = (-1)**g * sqrt(19.)
        a,b = 2+x*call,6+x*jam
        gaps.append(b-a)
        for _ in range(20):
            paired.add([0,a,b])
    totals = {p:[r[0]*400,0,0] for p,r in zip(plans,matrix)}
    report = paired.inspect(totals,0.,fixed=True)
    rows = [dict(action=k,target=a,total_ev=r[0]) for (k,a),r in zip(plans,matrix)]
    model = SimpleNamespace(main_outcomes=None,
                            finish=lambda p,r: (matrix,400.,[[1.,1.],[.8,1.],[1.25,1.]]))
    prices = [dict(effective_increase=i,pot=42,bb=6) for i in (0,0,increase)]
    result = base73.policy(rows,model,plans,plans[0],{},table(2,"river"),None,21,
                           pairing=report,deep_prices=prices)
    return result,rows,stdev(gaps)/sqrt(20.)


class Pressure173(TestCase):
    def test_equal_means_correlation_can_change_the_policy_either_way(self):
        for call,jam,old,new in ((1.4,1.5,"CALL","ALL_IN"),(-.7,.7,"ALL_IN","CALL")):
            b,rows,se = trial(call,jam)
            a = jam173.summary(b)
            self.assertEqual([r["total_ev"] for r in rows],[0.,2.,6.])
            self.assertEqual([p["gap"] for p in a["response"]],[3.8,4.,4.2])
            self.assertTrue(a["model_only"])
            self.assertAlmostEqual(a["direct"][0]["se"],se)
            self.assertAlmostEqual(a["reference_charge"][2],jam*b["sampling_risk"]["critical"])
            charge = se*b["sampling_risk"]["critical"]
            self.assertAlmostEqual(b["payoff"][2][-1],6.-charge)
            self.assertEqual(len(b["columns"]),4)
            self.assertEqual([a["before"][0],a["after"][0]],[old,new])
            self.assertTrue(a["changed"])
            self.assertEqual(max(rows,key=lambda r:r["policy_weight"])["action"],new)

    def test_no_jam_or_unmatched_keeps_the_old_game(self):
        for opts in (dict(kind="RAISE"),dict(increase=0)):
            b,_,_ = trial(1.,1.,**opts)
            self.assertIsNone(jam173.summary(b))
            self.assertNotIn("reference173",b["sampling_risk"])
            self.assertEqual(len(b["columns"]),4 if "kind" in opts else 3)

    def test_zero_observed_variance_never_removes_the_existing_charge(self):
        b,_,_ = trial(1.,1.)
        a = jam173.summary(b)
        self.assertTrue(a["direct"][0]["retained_reference"])
        self.assertNotEqual(a["charge"][2],0)
        self.assertEqual(a["charge"],a["reference_charge"])

    def test_real_matrix_legacy_replay_and_tampering(self):
        record = table(2,"river")
        opts = dict(seed=31,refine=False,samples=400,sampling_risk=True)
        raw = record["input_snapshot"]
        with patch.object(base73,"LIVE_PANEL_VERSION",173):
            q = json.loads(json.dumps(base73.run(record,**opts)))
        # Reconstruct exactly the previous pressure on identical trajectories.
        with patch.object(jam173,"compare",return_value=None),patch.object(base73,"LIVE_PANEL_VERSION",172):
            old = base73.run(record,**opts)
        self.assertEqual(verify81.verify(old,snapshot=raw)["status"],"verified")
        risk = q["baseline"]["sampling_risk"]
        self.assertEqual(risk["reference173"],old["baseline"]["solution"])
        self.assertEqual([r[:-1] for r in q["baseline"]["payoff"]],
                         [r[:-1] for r in old["baseline"]["payoff"]])
        with patch("poker_ai_pro.solve73.solve",side_effect=AssertionError):
            d = estimate(q,lambda _: "",require_verified=True,snapshot=raw)
        self.assertEqual(d["status"],"ready")
        study = d["ev95"]["jam173"]
        lead = d["actions"][0]
        self.assertEqual(study["after"],[lead["action"],lead["target"]])
        alt = d["ev95"]["candidates"][study["rival"]]
        self.assertEqual(study["alternative"],[alt["action"],alt["target"]])
        self.assertIn("全下抽样压力",d["ev95"]["detail"])
        for path in (("jam173","rival"),("jam173","response",0,"gap"),
                     ("jam173","charge",study["jam"]),("reference173","policy",0)):
            other = deepcopy(q)
            part = other["baseline"]["sampling_risk"]
            for k in path[:-1]:
                part = part[k]
            part[path[-1]] += 1
            self.assertEqual(verify81.verify(other,snapshot=raw)["status"],"rejected")
        del risk["jam173"]
        self.assertEqual(verify81.verify(q,snapshot=raw)["status"],"rejected")
