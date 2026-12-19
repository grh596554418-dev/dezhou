from dataclasses import replace
from fractions import Fraction
from random import Random
import unittest

from poker_ai_pro.poker_math.cards import DECK, best_rank
from poker_ai_pro.poker_math.equity import Combo, equity
from poker_ai_pro.poker_math.examples import MAIN_FIRST, SYNTHETIC_EXTRAS, call_case, odd_chip, side_pots, walk
from poker_ai_pro.poker_math.ledger import Action, build_ledger
from poker_ai_pro.poker_math.settlement import ExtraAccount, ExtraEntry, ScenarioRules, settle
from poker_ai_pro.poker_math.value import Branch, incremental_ev, single_pool_call


class StageThreeTests(unittest.TestCase):
    def test_walks_nine_and_eight_dealt(self):
        for seats, total, award in ((9, 36, 33), (8, 33, 30)):
            result = walk(seats)
            ledger = result["ledger"]
            settled = result["result"]
            self.assertEqual(sum(entry["kind"] == "ante" for entry in ledger["entries"]), seats)
            self.assertEqual((settled["total_in"], settled["refunds"], settled["payouts"]),
                             (total, ((2, 3),), ((2, award),)))
            self.assertEqual((settled["gross_residual"], settled["net_residual"]), (0, 0))
            self.assertEqual(settled["pots"][0]["contributors"], tuple(range(1, seats+1)))

    def test_folded_money_remains_but_seat_ineligible(self):
        ledger = build_ledger({1: 100, 2: 100, 3: 100}, 1, 2, (
            Action("preflop", 3, "wager", 15, "raise_to"),
            Action("preflop", 1, "wager", 12, "incremental"),
            Action("preflop", 2, "wager", 9, "incremental"),
            Action("flop", 1, "wager", 6, "incremental"),
            Action("flop", 2, "fold"),
            Action("flop", 3, "fold"),
        ), closed=True)
        result = settle(ledger, board=("2c", "3d", "4h"), rules=MAIN_FIRST, extras=SYNTHETIC_EXTRAS)
        self.assertEqual(result.total_in, 60)
        self.assertEqual(result.refunds, ((1, 6),))
        self.assertEqual(result.pots[0].gross, 54)
        self.assertEqual(result.pots[0].eligible, (1,))
        self.assertEqual(result.payouts, ((1, 53),))

    def test_raise_to_subtracts_current_street_amount_and_refunds_excess(self):
        ledger = build_ledger({1: 100, 2: 100}, 1, 2, (
            Action("preflop", 1, "wager", 30, "raise_to"),
            Action("preflop", 2, "fold"),
        ), closed=True)
        entry = next(e for e in ledger.entries if e.kind == "wager")
        self.assertEqual((entry.amount, entry.raw_amount, entry.semantics), (27, 30, "raise_to"))
        self.assertEqual(ledger.balances("refund"), {1: 24, 2: 0})

    def test_incomplete_or_unknown_amount_does_not_emit_settlement(self):
        actions = (Action("preflop", 1, "wager", 30, "raise_to"),)
        for declared in (False, True):
            result = settle(build_ledger({1: 100, 2: 100}, 1, 2, actions, closed=declared))
            self.assertFalse(result.pots)
            self.assertIsNone(result.payouts)
            self.assertIsNone(result.net_residual)
            self.assertEqual(result.refunds, ())
        ledger = build_ledger({1: 100, 2: 100}, 1, 2,
                              (Action("preflop", 1, "wager", 30, "unknown"),), closed=True)
        self.assertIn("preflop:seat_1:wager_amount_or_semantics_unknown", ledger.unresolved)
        self.assertFalse(ledger.closed)

    def test_invalid_amount_and_short_call_protection(self):
        for amount in (2.5, True, -1, 1):
            with self.subTest(amount=amount), self.assertRaises(ValueError):
                build_ledger({1: 100, 2: 100}, 1, 2,
                             (Action("preflop", 1, "wager", amount, "incremental"),), closed=True)

    def test_two_side_pots_single_hand_cap_and_independent_winners(self):
        example = side_pots()
        result = example["result"]
        self.assertEqual(result["total_in"], 712)
        self.assertEqual(result["refunds"], ((4, 80),))
        self.assertEqual([pot["gross"] for pot in result["pots"]], [252, 180, 200])
        self.assertEqual([pot["eligible"] for pot in result["pots"]], [(1, 2, 3, 4), (2, 3, 4), (3, 4)])
        self.assertEqual([pot["rake"] for pot in result["pots"]], [18, 0, 0])
        self.assertEqual(result["payouts"], ((1, 234), (2, 180), (3, 200)))
        self.assertEqual(result["net_residual"], 0)
        proportional = example["proportional_candidate"]
        self.assertEqual([pot["rake"] for pot in proportional["pots"]], [7, 5, 6])
        self.assertEqual(proportional["payouts"], ((1, 245), (2, 175), (3, 194)))
        unknown = example["unknown_policy"]
        self.assertIsNone(unknown["rake_total"])
        self.assertIsNone(unknown["payouts"])
        self.assertEqual(unknown["gross_residual"], 0)

    def test_odd_chip_waits_for_explicit_policy_and_button(self):
        example = odd_chip()
        self.assertEqual(example["result"]["payouts"], ((1, 11), (2, 10)))
        ledger = build_ledger({1: 100, 2: 100, 3: 100}, 1, 2, (
            Action("preflop", 3, "fold"), Action("preflop", 1, "wager", 3, "incremental"),
            Action("preflop", 2, "check")), closed=True)
        unresolved = settle(ledger, board=example["board"], holes=example["holes"], rules=MAIN_FIRST)
        self.assertIsNone(unresolved.pots[0].payouts)
        self.assertIn("pot_1_odd_chip_policy_or_button_unknown", unresolved.unresolved)

    def test_rake_rounding_and_unknown_basis(self):
        ledger = build_ledger({1: 100, 2: 100, 3: 100}, 1, 2,
                              (Action("preflop", 3, "fold"), Action("preflop", 1, "fold")), closed=True)
        # Net 15, unrounded rake .45.
        always = replace(MAIN_FIRST, eligibility="always")
        self.assertEqual(settle(ledger, board=(), rules=always).rake_total, 0)
        self.assertEqual(settle(ledger, board=(), rules=replace(always, rounding="ceil")).rake_total, 1)
        self.assertEqual(settle(ledger, board=(), rules=replace(always, rounding="nearest")).rake_total, 0)
        for key in ("basis", "rounding"):
            result = settle(ledger, board=(), rules=replace(always, **{key: "unknown"}))
            self.assertIn(f"rake_{key}_unknown", result.unresolved)
            self.assertIsNone(result.rake_total)
        with self.assertRaises(ValueError):
            ScenarioRules(eligibility="always")

    def test_best_hand_categories_and_kickers(self):
        self.assertEqual(best_rank(("As", "2s", "3s", "4s", "5s", "Td", "Jd")), (8, 5))
        self.assertGreater(best_rank(("Ac", "Ad", "Ah", "Kd", "Kh", "Ks", "2c")),
                           best_rank(("Kc", "Kd", "Kh", "2d", "2h", "As", "Qc")))
        self.assertGreater(best_rank(("9c", "9d", "Ac", "Ad", "Ks")),
                           best_rank(("9c", "9d", "Ac", "Ad", "Qs")))
        with self.assertRaises(ValueError):
            best_rank(("9c", "9c", "7c", "5c", "3c"))

    def test_exact_and_seeded_44_runout_equity(self):
        turn = ("2c", "3d", "7s", "9h")
        ranges = {1: (Combo(("As", "Ah")),), 2: (Combo(("Kd", "Kh")),)}
        exact = equity(turn, ranges, pools=((1, 2), (2,)))
        self.assertEqual(exact.trials, 44)
        self.assertEqual(exact.pools[0].shares, {1: Fraction(21, 22), 2: Fraction(1, 22)})
        self.assertEqual(exact.pools[1].shares, {2: Fraction(1)})
        sampled = equity(turn, ranges, method="sample", samples=1000, seed=293)
        self.assertEqual(sampled, equity(turn, ranges, method="sample", samples=1000, seed=293))
        lower, upper = sampled.pools[0].intervals95[1]
        self.assertLessEqual(lower, float(Fraction(21, 22)))
        self.assertGreaterEqual(upper, float(Fraction(21, 22)))

    def test_weighted_ranges_condition_on_blockers(self):
        board = ("2c", "3d", "7s", "9h", "Qh")
        ranges = {1: (Combo(("As", "Ah")),),
                  2: (Combo(("As", "2d"), 100), Combo(("7c", "7d"), 3), Combo(("Kd", "Kh"), 1))}
        result = equity(board, ranges)
        self.assertEqual((result.trials, result.total_weight), (2, 4))
        self.assertEqual(result.pools[0].shares, {1: Fraction(1, 4), 2: Fraction(3, 4)})

    def test_call_ev_ignores_prior_contributions_and_checks_break_even(self):
        result = call_case()
        self.assertEqual(result["call"]["net_ev"], Fraction(17, 2))
        self.assertEqual(result["fold"]["net_ev"], 0)
        self.assertTrue(all(row["new_contribution"] == 12 for row in result["call"]["branches"]))
        self.assertEqual(result["closed_single_pool_check"]["break_even_share"], Fraction(12, 41))
        self.assertEqual(single_pool_call(12, 41, Fraction(12, 41))["poker_ev"], 0)

    def test_unknown_special_account_withholds_net_ev_and_extras_are_separate(self):
        ledger = build_ledger({1: 100, 2: 100}, 1, 2, (Action("preflop", 1, "fold"),), closed=True)
        result = settle(ledger, board=(), rules=MAIN_FIRST)
        value = incremental_ev("fold", 1, (Branch("fold", Fraction(1), ledger, result, 4),))
        self.assertEqual(value.poker_ev, 0)
        self.assertIsNone(value.net_ev)
        self.assertIn("squid_unknown", value.unresolved)
        extras = (ExtraAccount("squid", "known", "synthetic external receipt",
                               (ExtraEntry(1, 9, True), ExtraEntry(1, -4, False))),
                  *SYNTHETIC_EXTRAS[1:])
        known = settle(ledger, board=(), rules=MAIN_FIRST, extras=extras)
        value = incremental_ev("fold", 1, (Branch("fold", Fraction(1), ledger, known, 4),))
        self.assertEqual(value.net_ev, 9)
        self.assertEqual(result.pots, known.pots)

    def test_seeded_random_all_in_ledgers_conserve_every_pool(self):
        rng = Random(37)
        rules = replace(MAIN_FIRST, allocation="proportional", odd_chips="clockwise_after_button",
                        label="synthetic proportional and clockwise")
        for _ in range(30):
            size = rng.randint(2, 9)
            totals = {seat: rng.randint(7, 320) for seat in range(1, size+1)}
            stacks = {seat: amount+3 for seat, amount in totals.items()}
            actions = tuple(Action("preflop", seat, "wager", amount-{1: 3, 2: 6}.get(seat, 0),
                                   "incremental") for seat, amount in totals.items())
            ledger = build_ledger(stacks, 1, 2, actions, closed=True)
            cards = rng.sample(DECK, 5+2*size)
            holes = {seat: tuple(cards[5+2*(seat-1):5+2*seat]) for seat in totals}
            result = settle(ledger, board=cards[:5], holes=holes, rules=rules,
                            button=1, extras=SYNTHETIC_EXTRAS)
            self.assertEqual(result.unresolved, ())
            self.assertEqual((result.gross_residual, result.net_residual), (0, 0))
            self.assertLessEqual(result.rake_total, 18)
            for pot in result.pots:
                self.assertEqual(sum(amount for _, amount in pot.payouts)+pot.rake, pot.gross)
                self.assertLessEqual({seat for seat, _ in pot.payouts}, set(pot.eligible))
