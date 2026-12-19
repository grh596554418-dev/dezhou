"""Reserve trials for uncertain aggressive recommendations, including a non-neutral one."""
from copy import deepcopy
import json
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

from poker_ai_pro.adaptive97 import Schedule
from poker_ai_pro.base73 import run
from poker_ai_pro.risk100 import Preview, risk_plans
from poker_ai_pro.sampling76 import Grouped
from poker_ai_pro.verify81 import verify
from tests.spots55 import table


def price(delta, pot=90, bb=6):
    return dict(effective_increase=delta, pot=pot, bb=bb)


def trial(matrix, *, kind="ALL_IN", amount=300, check=False, noise=20.):
    """Feed equal independent groups with alternating noise and an exact payoff matrix."""
    choices = [("CHECK" if check else "FOLD",0),("BET" if check else "CALL",12),(kind,amount)]
    prices = [price(0),price(0),price(amount)]
    if check:
        choices.append(("CHECK_FREE",0))
        prices.append(price(0))
    model = SimpleNamespace(finish=Mock(return_value=(matrix,1200.,[[1.,1.],[.8,1.]])))
    probe = Preview(choices,prices,model,choices[0],{},dict(input_snapshot={}),None,21)
    schedule = Schedule(choices, risk=probe if probe.eligible else None)
    paired = Grouped(choices)
    totals = {p:[0.,0.,0.] for p in choices}
    while schedule.next:
        while paired.draws < schedule.next:
            swing = noise * (-1)**paired.n
            observations = [0.,matrix[1][0]+swing,matrix[2][0]-swing/100]
            if check:
                observations.append(matrix[0][0])
            paired.add(observations)
            for k,x in zip(choices,observations,strict=True):
                totals[k][0] += x
                totals[k][2] += x*x
        before = deepcopy(totals)
        report = schedule.inspect(paired,totals)
        if before != totals:
            raise AssertionError("The provisional game changed accumulated rewards")
    return report["adaptive97"], model.finish


class Risk100(TestCase):
    def test_robust_jam_alone_can_activate_reserve(self):
        # Neutral CALL earns more, but the 2nd scenario makes it inferior.
        d, finish = trial([[0.,0.],[2.,-2.],[1.,1.]])
        audit = d["risk100"]
        self.assertEqual(audit["sources"],["policy"])
        self.assertEqual(audit["policy"],["ALL_IN",300])
        self.assertEqual(audit["neutral"],["CALL",12])
        self.assertEqual(d["samples"],2400)
        self.assertEqual(d["trace"][-2]["samples"],1200)
        self.assertEqual(d["trace"][-2]["next_samples"],2400)
        self.assertIsNone(d["trace"][-1]["next_samples"])
        self.assertEqual(finish.call_count,1)
        self.assertEqual(d["grid"][-2:], [1600,2400])
        self.assertAlmostEqual(d["alpha_per_pair_look"] * d["pairs"] * len(d["grid"]),.05)
        json.dumps(d,allow_nan=False)

    def test_neutral_deep_raise_and_alternate_check_plan(self):
        d, finish = trial([[1.,1.],[.5,-2.],[2.,-3.]], kind="RAISE",check=True)
        self.assertEqual((d["samples"],d["risk100"]["sources"]),(2400,["neutral"]))
        self.assertEqual(d["risk100"]["policy"],["CHECK_FREE",0])
        self.assertEqual(finish.call_args.args[0][0],("CHECK_FREE",0))
        self.assertEqual(finish.call_args.args[1],("CHECK",0))

    def test_no_reserve_for_nonwinning_jam_or_clear_lead(self):
        d, finish = trial([[0.,0.],[2.,2.],[-1.,-1.]])
        self.assertFalse(d["risk100"]["triggered"])
        self.assertEqual(d["samples"],1200)
        self.assertEqual(finish.call_count,1)
        clear, initial = trial([[0.,0.],[2.,2.],[20.,20.]],noise=.1)
        self.assertEqual(clear["samples"],400)
        self.assertFalse(clear["risk100"]["triggered"])
        initial.assert_not_called()

    def test_price_is_the_effective_increase_and_a_passive_jam_is_excluded(self):
        choices = [("FOLD",0),("CALL",6),("ALL_IN",5000),("RAISE",4444),("BET",4321)]
        prices = [price(0),price(0),price(0),price(239),price(240,pot=121)]
        self.assertEqual(risk_plans(choices,prices),{})
        prices[2:] = [price(1),price(240),price(240,pot=120)]
        self.assertEqual(set(risk_plans(choices,prices)),set(choices[2:]))

    def test_replay_and_explicit_cap_keep_the_same_trajectory_prefix(self):
        record = table(3,"preflop")
        q = run(record)
        d = q["paired71"]["adaptive97"]
        self.assertEqual(q["samples"],2400)
        self.assertTrue(d["risk100"]["triggered"])
        self.assertEqual(q["baseline"]["sampling"]["adaptive97"]["risk100"],d["risk100"])
        self.assertEqual(verify(q,require_baseline=True,snapshot=record["input_snapshot"])["status"],"verified")
        fixed = run(record,refine=False,samples=q["samples"],sampling_risk=True)
        self.assertEqual(q["actions"],fixed["actions"])
        self.assertEqual(q["baseline"]["payoff"],fixed["baseline"]["payoff"])
        self.assertNotIn("adaptive97",fixed["paired71"])
        explicit = run(record,adaptive_cap=1200)
        self.assertLessEqual(explicit["samples"],1200)
        self.assertNotIn("risk100",explicit["paired71"]["adaptive97"])
