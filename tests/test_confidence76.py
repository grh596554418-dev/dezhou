"""Pressure is a new game column, never a rewrite of the neutral EV."""
import json
from copy import deepcopy
from unittest import TestCase
from unittest.mock import Mock, patch

from poker_ai_pro.base73 import policy, run
from poker_ai_pro.confidence76 import pressure, eligible_prices
from poker_ai_pro.offline_review.training_capture import display
from poker_ai_pro.offline_review.unified69 import estimate
from poker_ai_pro.solve73 import solve
from tests.spots55 import table


def game(se, *, last="ALL_IN", overlap=True, delta=-5., other="CALL", stress=5., increase=500):
    actions = [("FOLD",0),(other,6),(last,597)]
    matrix = [[0.]*3,[2.]*3,[5.,5.,stress]]
    rows = [dict(action=k,target=t,total_ev=row[0]) for (k,t),row in zip(actions,matrix)]
    obs = dict(samples=400,method="paired",critical=3.,overlap=overlap,pairs=[
        dict(i=0,j=1,delta=-2.,se=.2),dict(i=0,j=2,delta=delta,se=se),
        dict(i=1,j=2,delta=-3.,se=se)])
    model = Mock()
    model.finish.return_value = matrix,320.,[[1.,1.],[.8,1.],[1.25,1.]]
    prices = [dict(effective_increase=x,pot=42,bb=6) for x in (0,0,increase)]
    audit = policy(rows,model,actions,actions[0],{},dict(input_snapshot={}),None,21,
                   pairing=obs,deep_prices=prices)
    return dict(baseline=audit,paired71=obs,actions=rows,samples=400,
                future72=dict(street="river"),street="river")


class Confidence(TestCase):
    def test_high_variance_jam_changes_solution_with_full_certificate(self):
        q = game(5.)
        before = deepcopy(q)
        d = estimate(q,display)
        self.assertEqual(q,before)
        b = q["baseline"]
        self.assertEqual(b["level"],"B")
        risk = b["sampling_risk"]
        self.assertEqual((risk["original_lead"],risk["lead"]),(2,1))
        self.assertEqual(b["payoff"][2],[5.,5.,5.,-10.])
        self.assertEqual(b["payoff"][1],[2.]*4)
        self.assertEqual(risk["full_stress"],[0.,1.4,-10.])
        self.assertEqual(q["actions"][2]["total_ev"],5.)
        self.assertEqual(d["actions"][0]["action"],"CALL")
        self.assertFalse(d["scenario_sensitive"])
        self.assertTrue(d["criterion_changed"])
        self.assertEqual(d["confidence"]["label"],"高度不确定")
        for label in ("高度不确定","抽样压力改变首选","正确率"):
            self.assertIn(label,d["text"])
        diagnostic = [row[:-1]+[x] for row,x in zip(b["payoff"],risk["full_stress"])]
        for m,solution in ((b["payoff"],b["solution"]),(diagnostic,risk["full_solution"]),
                           ([r[:-1] for r in b["payoff"]],risk["original_solution"])):
            low = min(sum(p*x for p,x in zip(solution["policy"],col,strict=True)) for col in zip(*m))
            high = max(sum(y*x for y,x in zip(solution["dual"],row,strict=True)) for row in m)
            self.assertAlmostEqual(low,high)
        json.dumps(d,allow_nan=False)

    def test_no_deep_increase_keeps_original_solution_and_stress_diagnostic(self):
        q = game(5.,increase=239)
        b = q["baseline"]
        risk = b["sampling_risk"]
        self.assertFalse(risk["applied"])
        self.assertIsNone(risk["column"])
        self.assertEqual(b["solution"],risk["original_solution"])
        self.assertEqual(len(b["columns"]),3)
        self.assertTrue(risk["full_changed"])
        self.assertFalse(risk["changed"])
        self.assertIn("全量压力对照",estimate(q,display)["text"])
        self.assertEqual(estimate(q,display)["confidence"]["label"],"高度不确定")

    def test_exposure_cutoffs_and_covered_sizes(self):
        for bb in (4,6):
            matched = 40*bb
            plans = [("RAISE",matched),("ALL_IN",999),("BET",matched),("CALL",matched)]
            for inc,pot,qualifies in ((matched,20*bb,True),(matched-1,19*bb,False),
                                      (matched,20*bb+1,False)):
                prices = [dict(effective_increase=inc,pot=pot,bb=bb) for _ in plans]
                self.assertEqual(eligible_prices(plans,prices),[qualifies]*3+[False])

    def test_no_action_type_penalty(self):
        for action in ("RAISE","ALL_IN"):
            d = estimate(game(.2,last=action,overlap=False),display)
            self.assertEqual(d["actions"][0]["action"],action)
            self.assertFalse(d["confidence"]["risk_changed"])
            self.assertIn("较稳定",d["text"])
        d = estimate(game(.2,last="RAISE"),display)
        self.assertIn("存在分歧",d["text"])

    def test_switch_type_and_size_in_both_games(self):
        for prior,change,label in [("CALL","action","高度不确定"),("RAISE","size","存在分歧")]:
            for criterion,se,scenario in [("pressure",5.,5.),("scenario",.2,-1.)]:
                data = game(se,other=prior,last="RAISE",overlap=False,stress=scenario)
                d = estimate(data,display)
                self.assertEqual(d["confidence"]["switches"][criterion],change)
                self.assertIn(label,d["text"])
                self.assertIn("首选动作" if change=="action" else "首选金额",d["text"])

    def test_keep_original_scale_when_check_free_selected(self):
        raw = [("CHECK",0),("BET",18),("CHECK_FREE",0)]
        sample = dict(plans=raw,samples=400,critical=3.,method="paired",pairs=[
            dict(i=0,j=1,delta=2.,se=.25),dict(i=0,j=2,delta=-4.,se=.5),
            dict(i=1,j=2,delta=-6.,se=.45)])
        values,risk = pressure([[4.],[-2.]],[raw[2],raw[1]],raw[0],sample)
        self.assertEqual(values,[2.5,-2.75])
        self.assertEqual(risk["reference"],["CHECK",0])
        self.assertEqual(risk["plan_indices"],[2,1])

    def test_mismatched_pairs_and_second_solve_failure(self):
        bad = game(.1,delta=-6.)
        self.assertEqual(bad["baseline"]["level"],"C")
        self.assertFalse(any("policy_weight" in a for a in bad["actions"]))
        self.assertIn("高度不确定",estimate(bad,display)["text"])
        with patch("poker_ai_pro.solve73.solve",
                   side_effect=[solve([[0.]*3,[2.]*3,[5.]*3]),ArithmeticError("bad")]):
            rejected = game(.4)
        self.assertEqual(rejected["baseline"]["level"],"C")
        self.assertNotIn("solution",rejected["baseline"])
        self.assertNotIn("policy_weight",estimate(rejected,display)["actions"][0])

    def test_fixed_sampling_opt_in_preserves_original_game(self):
        record = table(2,"river")
        opts = dict(samples=400,refine=False,seed=31)
        original = run(record,**opts)
        q = run(record,**opts,sampling_risk=True)
        base = q["baseline"]
        self.assertEqual(base["level"],"B")
        self.assertEqual([m[:-1] for m in base["payoff"]],original["baseline"]["payoff"])
        self.assertEqual(base["columns"][:-1],original["baseline"]["columns"])
        self.assertEqual(base["sampling_risk"]["original_solution"],original["baseline"]["solution"])
        self.assertEqual([a["total_ev"] for a in q["actions"]],
                         [a["total_ev"] for a in original["actions"]])

    def test_training_default_and_incomplete_squid(self):
        record = table(2,"river")
        q = run(record)
        self.assertEqual(len(q["baseline"]["columns"]),4)
        rating = estimate(q,display)["confidence"]
        self.assertIn(rating["label"],("较稳定","存在分歧","高度不确定"))
        record["input_snapshot"]["replay"]["game"] = "classic-squid"
        q = run(record)
        self.assertEqual(q["baseline"]["level"],"blocked")
        self.assertNotIn("sampling_risk",q["baseline"])
        self.assertFalse(estimate(q,display)["actions"])

