from itertools import combinations
import json
from unittest import TestCase
from unittest.mock import patch

from poker_ai_pro.g54.poker_math.squid_round import SquidRound
from poker_ai_pro.squid57 import forecast
from poker_ai_pro.squid_audit79 import audit_round


def oracle(state, hero, awards, speed=1., weights=None):
    """Average the exact subset DP after each possible main-pot result."""
    rates = list(weights) if weights is not None else [1.]*9
    rates[hero-1] *= speed
    branches = [(mass, forecast(state.after_hand(s) if s is not None else state, rates))
                for s, mass in awards.items() if mass]
    return {key: [sum(p * report[key][seat] for p, report in branches)
                  for seat in range(1, 10)] for key in ("payer", "transfer")}


class SquidAudit(TestCase):
    def compare(self, state, hero, awards, weights=None):
        result = audit_round(state, hero, awards, weights=weights)
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
        self.assertAlmostEqual(result["payer_sum"], 1.)
        self.assertAlmostEqual(result["transfer_sum"], 0.)
        self.assertEqual([s["speed"] for s in result["sensitivity"]], [1., .5, 2.])
        for row in result["sensitivity"]:
            expected = oracle(state, hero, awards, row["speed"], weights)
            if row["speed"] == 1.:
                for key in ("payer", "transfer"):
                    for actual, target in zip(result[key], expected[key], strict=True):
                        self.assertAlmostEqual(actual, target)
            self.assertAlmostEqual(row["hero_risk"], expected["payer"][hero-1])
            self.assertAlmostEqual(row["hero_transfer"], expected["transfer"][hero-1])
        return result

    def test_three_speeds_at_every_depth_and_both_stakes(self):
        for bb in (4, 6):
            for n in range(9):
                state = SquidRound(frozenset(range(1, n+1)), bb)
                awards = {None: 1.} if state.complete else {None: .2, 8: .3, 9: .5}
                result = self.compare(state, 8, awards)
                neutral, slow, fast = [r["hero_risk"] for r in result["sensitivity"]]
                self.assertLessEqual(fast, neutral)
                self.assertLessEqual(neutral, slow)

    def test_default_never_calls_subset_dp_per_candidate(self):
        with patch("poker_ai_pro.squid_audit79.forecast", side_effect=AssertionError("unexpected DP")):
            for count in range(9):
                for holders in combinations(range(1, 10), count):
                    state = SquidRound(frozenset(holders))
                    result = audit_round(state, 1, {None: 1.}, weights=[3]*9)
                    self.assertAlmostEqual(sum(result["transfer"]), 0.)
                    for seat, chance in enumerate(result["payer"], 1):
                        self.assertEqual(chance, 0. if seat in holders else 1/(9-count))

    def test_unequal_weights_and_frozen_results(self):
        state = SquidRound(frozenset((2, 4, 6, 8)), 4)
        weights = [2, 9, 1, 3, 4, 6, 3, 1, 8]
        awards = {None: .3, 3: .5, 9: .2}
        result = self.compare(state, 3, awards, weights)
        self.assertEqual(result["method"], "subset_dp")
        self.assertEqual(result["payer"], audit_round(state, 3, awards, weights=[2*w for w in weights])["payer"])
        result["payer"][0] = -1.
        self.assertGreater(audit_round(state, 3, awards, weights=weights)["payer"][0], 0.)
        self.assertEqual(self.compare(state, 4, awards, weights)["hero_risk"], 0.)

    def test_last_award_holder_and_tie(self):
        for bb in (4, 6):
            state = SquidRound(frozenset(range(1, 8)), bb)
            for winners in ({7}, {7, 8}, {8, 9}):
                report = audit_round(state, 8, {state.award_for_pot(winners): 1.})
                self.assertEqual(report["hero_risk"], .5)
            result = audit_round(state, 8, {9: 1.})
            self.assertEqual(result["hero_risk"], 1.)
            self.assertEqual(result["hero_transfer"], -48*bb)
            self.assertEqual(result["transfer"][8], 6*bb)
            self.assertTrue(all(x["hero_risk"] == 1. for x in result["sensitivity"]))
            self.assertEqual(audit_round(state, 8, {8: 1.})["hero_risk"], 0.)

    def test_invalid_weights_bad_evidence_and_settled_round(self):
        state = SquidRound(frozenset((1, 2)))
        for awards in ({}, {1: 1.}, {True: 1.}, {0: 1.}, {None: .4}, {3: float("nan")},
                       {None: -.2, 4: 1.2}, {3: True}):
            with self.assertRaises(ValueError):
                audit_round(state, 3, awards)
        for weights in ([1]*8, [1]*8+[False], [1]*8+[0.], [1]*8+[float("inf")]):
            with self.assertRaises(ValueError):
                audit_round(state, 3, {None: 1.}, weights=weights)
        with self.assertRaises(ValueError):
            audit_round(SquidRound(frozenset(range(1, 9))), 9, {9: 1.})

    def test_baseline_all_seats_and_reference_deltas_match_dp(self):
        from coverage73 import classic, small
        from poker_ai_pro.base73 import run
        from tests.spots55 import _build
        for bb in (4, 6):
            closed = _build("final", 9, 2, "river", dict(
                preflop=[(i, None) for i in (4, 5, 6, 7, 8, 9, 1)] + [(2, 18), (3, 18)],
                flop=[(2, 0), (3, 0)], turn=[(2, 0), (3, 0)], river=[(2, 0), (3, 42)]),
                {2: 63, 3: 63})
            closed["input_snapshot"]["replay"]["game"] = "classic-squid"
            closed["input_snapshot"]["state"].update(
                squid_remaining=1, squid_owners=["present"] + ["absent"]*2 + ["present"]*6,
                hero_cards=["As", "Ks"], visible_cards=["Qs", "Js", "Ts", "2h", "3d"])
            for record in (closed, classic("flop", 4)):
                if bb == 4:
                    small(record)
                q = run(record) if record is closed else run(record, refine=False, samples=32)
                info = q["baseline"]["squid79"]
                self.assertEqual(info["bb"], bb)
                hero = info["hero"]
                state = SquidRound(frozenset(info["holders"]), bb)
                ref = info["reference"]
                for row in [ref, *info["rows"]]:
                    awards = {None: row["split"] + row["holder_win"], **dict(enumerate(row["award"], 1))}
                    for j, speed in enumerate(info["speeds"]):
                        dp = oracle(state, hero, awards, speed)
                        self.assertAlmostEqual(row["payer"][j], dp["payer"][hero-1])
                        self.assertAlmostEqual(row["transfer"][j], dp["transfer"][hero-1])
                        self.assertAlmostEqual(row["delta"][j], dp["transfer"][hero-1] - ref["transfer"][j])
                        if j == 0:
                            for key in ("payer", "transfer"):
                                for actual, value in zip(row["audit"][key], dp[key], strict=True):
                                    self.assertAlmostEqual(actual, value)
                if record is closed:
                    self.assertEqual(info["enumerated_combos"], 990)
                    self.assertAlmostEqual(info["rows"][1]["delta"][0], 54*bb)
