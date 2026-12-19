"""Independent finite-game, settlement and weighted river verification."""
from copy import deepcopy
import json
from unittest import TestCase
from unittest.mock import patch

from accept64 import cases
from coverage73 import classic, small
from poker_ai_pro.base73 import run
from poker_ai_pro.verify81 import verify
from tests.test_squid79 import closed


def mixed():
    return dict(samples=10,actions=[
        dict(action="CHECK",target=0,chip_ev=3,squid_ev=-1,total_ev=2,policy_weight=.5,stress_min=0),
        dict(action="BET",target=24,chip_ev=-1,squid_ev=1,total_ev=0,policy_weight=.5,stress_min=0)],
        baseline=dict(level="B",formal=False,method="restricted_maximin",gap=0,
          actions=[["CHECK",0],["BET",24]],min_effective_samples=10,
          columns=[[1.,1.],[.8,1.]],payoff=[[2.,0.],[0.,2.]],
          solution=dict(formal=False,method="restricted_maximin",policy=[.5,.5],
                        dual=[.5,.5],value=1.,lower=1.,upper=1.,gap=0.)))


class Verify81(TestCase):
    def reject(self,source,edits):
        for path,value in edits:
            with self.subTest(path=path,value=str(value)[:20]):
                q=deepcopy(source)
                q["baseline"]["verify81"]=dict(status="verified")
                parent=q
                for key in path[:-1]:
                    parent=parent[key]
                parent[path[-1]]=value
                result=verify(q)
                self.assertEqual(result["status"],"rejected",result)
                self.assertFalse(result["formal"])
                json.dumps(result,allow_nan=False)

    def test_independent_mixed_certificate_and_best_responses(self):
        q=mixed()
        before=deepcopy(q)
        with patch("poker_ai_pro.solve73.solve",side_effect=AssertionError("must not re-solve")):
            report=verify(q)
        self.assertEqual(q,before)
        self.assertEqual(report["status"],"verified")
        self.assertEqual((report["lower"],report["upper"],report["value"]),(1.,1.,1.))
        self.assertFalse(report["formal"])
        # Both distributions still sum to one and the row weights agree,
        # but the primal strategy now guarantees only 0.5.
        q["baseline"]["solution"]["policy"]=[.25,.75]
        for row,w in zip(q["actions"],[.25,.75]):
            row["policy_weight"]=w
        self.assertEqual(verify(q)["reason"],"bounds")
        self.reject(mixed(),[(("baseline","solution",name),bad)
            for name,bad in [("policy",[1.,1.]),("policy",[True,0]),("policy",[.5]),
                             ("dual",[-.5,1.5]),("dual",[1.,0.]),("dual",[float("nan"),0]),
                             ("upper",2),("lower",0),("gap",-1.),("value",.75),("formal",True)]])

    def test_invalid_rows_and_untrusted_cached_label(self):
        self.reject(mixed(),[
            (("actions",1,"target"),25),(("actions",0,"target"),False),
            (("actions",0,"chip_ev"),1),(("actions",1,"squid_ev"),None),
            (("actions",1,"policy_weight"),.25),(("actions",0,"stress_min"),-1),
            (("baseline","actions",0,1),False),(("baseline","solution"),None),
            (("baseline","payoff",0,0),1.),(("baseline","payoff",0,1),float("inf")),
            (("baseline","payoff",1),[1.]),(("baseline","columns",0),[.8,1.]),
            (("baseline","gap"),1.),(("baseline","min_effective_samples"),11),
            (("baseline","level"),"C"),(("samples",),0)])

    def test_real_strategy_and_deep_stress_column(self):
        for r in (classic("flop",2),small(classic("river",3))):
            q=run(r,refine=False,samples=400,sampling_risk=True)
            actual=verify(json.loads(json.dumps(q)))
            self.assertEqual(actual["status"],"verified",actual)
            self.assertEqual(actual["scope"],"finite_game")
            self.assertAlmostEqual(actual["neutral_value"],
                sum(a["policy_weight"]*a["total_ev"] for a in q["actions"]))
            self.assertGreaterEqual(actual["neutral_value"]+1e-6,actual["value"])
            self.reject(q,[(("baseline","sampling_risk","scenario_count"),-1),
                           (("baseline","sampling_risk","lead"),len(q["actions"]))])

    def test_river_is_weighted_only(self):
        for record in (next(cases())[1],closed(False),closed(True)):
            q=run(record)
            result=verify(q)
            self.assertEqual(result["scope"],"weighted_river_showdown")
            self.assertEqual((result["status"],result["enumerated_combos"]),("verified",990))
            self.assertFalse(result["formal"])
            self.assertNotIn("value",result)
            self.reject(q,[(("enumeration","outcomes"),dict(win=.5,tie=.1,loss=.3)),
                (("enumeration","outcomes"),dict(win=1.,tie=.1,loss=-.1)),
                (("enumeration","enumerated_combos"),989),(("samples",),True),
                (("actions",0,"mc95"),.1),(("actions",1,"action"),"BET"),
                (("street",),"flop"),(("baseline","solution"),{})])

    def test_estimates_and_missing_evidence_not_promoted(self):
        self.assertEqual(verify({})["status"],"skipped")
        self.assertEqual(verify({},require_baseline=True)["status"],"rejected")
        with patch("poker_ai_pro.solve73.solve",side_effect=ArithmeticError("bad basis")):
            failure=run(classic("flop",2),samples=3,refine=False)
        bad=closed(True)
        bad["input_snapshot"]["state"]["squid_owners"]=None
        for q,reason in ((failure,"conditional_ev"),(run(bad),"blocked")):
            result=verify(q,require_baseline=True)
            self.assertEqual((result["status"],result["reason"]),("skipped",reason))
