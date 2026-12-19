"""Independent order enumeration, settlement controls and worker diagnostics."""
from itertools import permutations
import json
from math import fsum
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from coverage73 import classic, small
from poker_ai_pro.base73 import run
from poker_ai_pro.g54.poker_math.squid_round import SEATS, SquidRound
from poker_ai_pro.offline_review.training_capture import TrainingAdvice
from poker_ai_pro.squid57 import forecast
from poker_ai_pro.squid79 import summarize
from poker_ai_pro.squid99 import project
from poker_ai_pro.squid_audit79 import audit_round
from tests.spots55 import table
from tests.test_squid79 import closed


def brute_force(state, awards, rates):
    """Rank every possible future award order. Last remaining seat pays."""
    result = [0.] * 9
    for winner, mass in awards.items():
        for order in permutations(SEATS - state.holders - {winner}):
            weight = mass
            for i, seat in enumerate(order[:-1]):
                weight *= rates[seat-1] / sum(rates[s-1] for s in order[i:])
            result[order[-1]-1] += weight
    return result


class Squid99(TestCase):
    def test_all_rates_permuted_against_independent_order_enumeration(self):
        awards = {None:.35, 2:.45, 6:.2}
        rates = [3., .1, 1., .5, .5, 4., 2., 9., 7.]
        for bb in (4, 6):
            state = SquidRound(frozenset({3, 5, 7, 9}), bb)
            expected = brute_force(state, awards, rates)
            oracle = audit_round(state, 4, awards, weights=rates)
            for scale in (1., 10., 1.e307, 1.e-100):
                result = project(state, awards, [scale*w for w in rates])
                self.assertAlmostEqual(fsum(result["payer"]), 1.)
                self.assertAlmostEqual(fsum(result["transfer"]), 0.)
                for i,p in enumerate(expected):
                    self.assertAlmostEqual(result["payer"][i], p, places=12)
                    self.assertAlmostEqual(result["transfer"][i], 6*bb*(1-9*p))
                    self.assertAlmostEqual(result["transfer"][i], oracle["transfer"][i])

    def test_nine_nonholders_exact_and_all_hero_speed_columns(self):
        state = SquidRound()
        weights = list(range(1, 10))
        exact = forecast(state, weights)
        full = project(state, {None:1.}, weights)
        for s in SEATS:
            self.assertAlmostEqual(full["payer"][s-1], exact["payer"][s])
            self.assertAlmostEqual(full["transfer"][s-1], exact["transfer"][s])
        for n in range(8):
            state = SquidRound(frozenset(range(10-n, 10)))
            awards = {None:.4, 2:.2, 1:.4}
            legacy = audit_round(state, 1, awards)
            for r in legacy["sensitivity"]:
                new = project(state, awards, [r["speed"]] + [1.]*8)
                self.assertAlmostEqual(new["payer"][0], r["hero_risk"], places=12)
                self.assertAlmostEqual(new["transfer"][0], r["hero_transfer"])

    def test_guard_and_terminal(self):
        state = SquidRound(frozenset(range(3,10)))
        rates = [1.]*9
        for values in (rates[:-1], [False]*9, [float("nan")]*9, [float("inf")]*9,
                       [0.]*9, [-.5]*9, [10**400]*9, None):
            with self.assertRaises(ValueError):
                project(state, {1:1}, values)
        for awards in ({0:1}, {3:1}, {True:1}, {2:True}, {None:.9}, {None:float("nan")},
                       {None:-.5, 2:1.5}, {}):
            with self.assertRaises(ValueError):
                project(state, awards, rates)
        for invalid in (None, state.after_hand(1), SquidRound(big_blind=7)):
            with self.assertRaises(ValueError):
                project(invalid, {None:1}, rates)
        self.assertEqual(project(state,{2:1},rates)["transfer"],[-288.] + [36.]*8)

    def test_counterfactual_switch_and_tied_leaders(self):
        state = SquidRound(frozenset(range(3,10)))
        check, free, bet = ("CHECK",0), ("CHECK_FREE",0), ("BET",36)
        outcomes = {check:[2,0,0,2]+[0]*6, free:[2,1,1]+[0]*7, bet:[0,4]+[0]*8}
        # The reference is the original CHECK, outside the displayed plans.
        # At equal speeds CHECK_FREE and CHECK both leave 50% payer risk.
        for cost in (150., 162.):
            rows = [dict(action="CHECK",target=0,chip_ev=0.,squid_ev=0.,total_ev=0.),
                    dict(action="BET",target=36,chip_ev=-cost,squid_ev=162.,total_ev=162.-cost)]
            result = summarize(state,1,rows,[free,bet],check,outcomes,4)["stress99"]
            self.assertEqual(result["reference_plan"], "CHECK")
            self.assertEqual(result["rows"][0]["plan"], "CHECK_FREE")
            self.assertEqual(result["rows"][1]["squid_range"], [108.,216.])
            self.assertEqual(result["rows"][1]["total_range"], [108.-cost,216.-cost])
            self.assertEqual(result["leader_changed"], cost == 150.)
            self.assertEqual(result["neutral_leaders"], [1] if cost == 150. else [0,1])
            self.assertEqual(result["common_leaders"], [])
            slow,fast = result["scenarios"]
            self.assertEqual((slow["seat"],slow["rate"],fast["rate"]), (2,.5,2.))
            self.assertEqual(slow["change"], "action" if cost == 150. else "none")
            self.assertEqual(fast["change"], "none")
            self.assertAlmostEqual(slow["squid_ev"][0], -27.)
            self.assertAlmostEqual(slow["squid_ev"][1], 108.)
            self.assertFalse(result["calibrated"] or result["used_for_policy"])

    def test_two_bet_sizes_can_exchange_the_lead(self):
        state = SquidRound(frozenset(range(3,10)))
        check, low, high = ("CHECK",0), ("BET",60), ("BET",150)
        outcomes = {check:[2]+[0]*9, low:[1,1]+[0]*8, high:[0,2]+[0]*8}
        rows = [dict(action="CHECK",target=0,chip_ev=0.,squid_ev=0.,total_ev=0.),
                dict(action="BET",target=60,chip_ev=-45.,squid_ev=81.,total_ev=36.),
                dict(action="BET",target=150,chip_ev=-120.,squid_ev=162.,total_ev=42.)]
        result = summarize(state,1,rows,[check,low,high],check,outcomes,2)["stress99"]
        self.assertEqual(result["neutral_leaders"],[2])
        self.assertEqual(result["scenarios"][0]["leaders"],[1])
        self.assertEqual(result["scenarios"][0]["change"],"size")
        self.assertEqual(result["scenarios"][1]["change"],"none")
        self.assertTrue(result["leader_changed"])

    def test_same_hand_outcomes_and_policy_no_extra_solver_columns(self):
        for r in (classic("turn",3), small(classic("flop",4))):
            args = dict(samples=31,refine=False)
            q = run(r,**args)
            with patch("poker_ai_pro.squid79.diagnose",return_value=None):
                before = run(r,**args)
            self.assertEqual(before["actions"], q["actions"])
            for k in ("columns","payoff","solution"):
                self.assertEqual(before["baseline"][k],q["baseline"][k])
            detail = q["baseline"]["squid79"]
            stress = detail["stress99"]
            self.assertEqual(stress["neutral_leaders"], detail["total_leads"])
            self.assertEqual(len(stress["scenarios"]), 10)
            state = SquidRound(frozenset(detail["holders"]), detail["bb"])
            for scenario in stress["scenarios"]:
                rates = [1.]*9
                rates[scenario["seat"]-1] = scenario["rate"]
                def net(entry):
                    awards = {None:entry["no_award"],**dict(enumerate(entry["award"],1))}
                    return audit_round(state,detail["hero"],awards,weights=rates)["hero_transfer"]
                ref = net(detail["reference"])
                self.assertAlmostEqual(scenario["reference_transfer"],ref)
                for i, row in enumerate(q["actions"]):
                    delta = net(detail["rows"][i]) - ref
                    self.assertAlmostEqual(scenario["squid_ev"][i],delta)
                    self.assertAlmostEqual(scenario["total_ev"][i],row["chip_ev"]+delta)

    def test_holder_fixed_unknown_and_standard_excluded(self):
        r = classic("river", 3)
        r["input_snapshot"]["state"]["squid_owners"] = ["absent","present"]+["absent"]*5+["present"]*2
        b = run(r,refine=False,samples=20)["baseline"]
        stress = b["squid79"]["stress99"]
        self.assertFalse(stress["leader_changed"])
        self.assertTrue(all(row["squid_range"] == [0.,0.] for row in stress["rows"]))
        r["input_snapshot"]["state"]["squid_remaining"] = 1
        for record in (r, table(2,"river")):
            self.assertNotIn("squid79",run(record,refine=False,samples=20)["baseline"])

    def test_background_worker_and_logged_river_order(self):
        record = dict(closed(False),ledger_status="READY")
        worker = TrainingAdvice()
        self.addCleanup(worker.close)
        worker.update(record)
        worker.job.result(timeout=20)
        worker.update(record)
        self.assertEqual(worker.decision["status"],"ready")
        with TemporaryDirectory() as folder:
            path = Path(folder)/"decision.jsonl"
            worker.log_rendered(path,11)
            entry = json.loads(path.read_text(encoding="utf8"))
        b = entry["baseline"]
        self.assertEqual(b["verify81"]["status"],"verified")
        stress = b["squid79"]["stress99"]
        self.assertEqual(stress["rows"][1]["action"],"CALL")
        self.assertEqual(stress["rows"][1]["squid_range"],[108.,216.])
        self.assertEqual(stress["neutral_leaders"],[1])
        self.assertLess(stress["max_transfer_residual"],1e-8)
        self.assertLess(stress["max_parity_error"],1e-8)
