"""Unit controls use separate cards and seeds, not the V174 holdout grid."""
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from poker_ai_pro import holdout174 as h


CARDS = {
    "pre": (("Ah", "9c"), ()),
    "post": (("Ah", "9c"), ("Ts", "2c", "9s", "4d", "8d")),
    "high": (("Ac", "Kc"), ("Qc", "Jc", "Tc", "3h", "6s")),
    "low": (("2h", "3h"), ("Kd", "Js", "9c", "7h", "5d")),
}


@patch.dict(h.SPOTS, CARDS)
class TestHoldout174(TestCase):
    def test_verified_pre_and_river(self):
        for spot in ("pre", "post"):
            view = h._spot(spot, 4, 35, 4174)
            actions, lead, log = h._solve(view, 4174)
            self.assertIn(lead, actions)
            self.assertIn(("ALL_IN", view.ceiling), actions)
            self.assertTrue(log["review"]["pilot_verified"])
            self.assertIn(log["review"]["final"], (24, 400, 1200))
            if log["predicted_call"] is not None:
                self.assertEqual(log["prediction_paths"], log["review"]["final"])
            self.assertEqual(view.board, CARDS[spot][1])

    def test_independent_positive_and_negative_controls(self):
        for spot, jam_status, check_status in (
                ("high", "strong_jam", "missed_jam"), ("low", "false_jam", "avoided_jam")):
            view = h._spot(spot, 6, 40, 341)
            bins = h._bins(view, 341)
            self.assertEqual(sum(bins.values()), 990)
            check, bet, jam = ("CHECK", 0), ("BET", 12), ("ALL_IN", view.ceiling)
            actions = [check, bet, jam]
            for lead, status in ((jam, jam_status), (check, check_status)):
                row = h._score(view, actions, lead, "loose", bins)
                self.assertEqual(row["status"], status)
                self.assertEqual(row["interval_bb"], [row["jam_minus_best_other_bb"]]*2)
                self.assertGreater(row["jam_call"], h._score(view, actions, lead, "tight", bins)["jam_call"])

    def test_preflop_sampling_and_uncertainty(self):
        v = h._spot("pre", 4, 35, 381)
        actions = [("FOLD", 0), ("CALL", v.call), ("ALL_IN", v.ceiling)]
        with patch.object(h, "DRAWS", 48):
            bins = h._bins(v, 941)
            self.assertEqual(bins, h._bins(v, 941))
            self.assertNotEqual(bins, h._bins(v, 942))
        row = h._score(v, actions, actions[-1], "tight", bins)
        self.assertEqual(row["samples"], 48)
        lo, hi = row["interval_bb"]
        self.assertLess(lo, row["jam_minus_best_other_bb"])
        self.assertGreater(hi, row["jam_minus_best_other_bb"])

    def test_payments_against_project_ledger(self):
        for name in ("pre", "post"):
            for bb in (4, 6):
                deal = h._deal(name, bb, 174)
                view = h._spot(name, bb, 30, 174)
                r1 = h.mask_rank(deal.board + deal.holes[0])
                r9 = h.mask_rank(deal.board + deal.holes[8])
                outcome = (r1 > r9) - (r1 < r9)
                options = [("ALL_IN", view.ceiling)]
                if name == "pre":
                    options.extend([("FOLD", 0), ("CALL", bb), ("RAISE", 3*bb)])
                else:
                    options.extend([("CHECK", 0), ("BET", 3*bb)])
                for action in options:
                    for tier in (0, 3):
                        def play(v):
                            if v.seat not in (1, 9):
                                return "FOLD", 0
                            if v.seat == 1 and v.street == view.street:
                                return action
                            if v.seat == 9 and v.due and not tier:
                                return "FOLD", 0
                            return ("CALL" if v.due else "CHECK"), v.call

                        result = h.hand112.play(deal, play, stacks=dict.fromkeys(h.table111.SEATS, bb*30))
                        payoff, _ = h._pay(view, action, "loose", tier, outcome)
                        self.assertEqual(payoff, result.net[1]+bb*30-view.stack)

    def test_unchanged_input_conflict_and_excess(self):
        common = dict(seed=3, input_sha256="first", spot="test", bb=4, depth_bb=92, street="river",
                      lead=["CHECK", 0], review={}, predicted_call=.5, prediction_paths=20)
        first = dict(common, style="tight", interval_bb=[-2., -1.], status="avoided_jam")
        second = dict(common, style="loose", interval_bb=[1., 4.], status="missed_jam")
        third = dict(first, input_sha256="second", interval_bb=[-.5, .5], status="uncertain")
        fourth = dict(second, input_sha256="second")
        rows = [first, second, third, fourth]
        audit = h.direction(rows)
        self.assertEqual(audit["classified"], 3)
        self.assertEqual(audit["minimum_errors"], 1)
        self.assertEqual(audit["extra_errors"], 1)
        self.assertEqual(audit["observed_errors"], 2)
        self.assertEqual(audit["conflict_views"][0]["input_sha256"], "first")
        self.assertEqual(audit["excess_views"][0]["input_sha256"], "second")
        with self.assertRaises(ValueError):
            h.direction([first, dict(second, lead=["ALL_IN", 100])])
        with self.assertRaises(ValueError):
            h.direction([first, dict(second, status="uncertain")])
        with self.assertRaises(ValueError):
            h.direction([first])

    def test_verify_original_and_independent_seed(self):
        with TemporaryDirectory() as root, patch.dict(h.SPOTS, {"air": CARDS["low"]}, clear=True), \
                patch.object(h, "LIVE_PANEL_VERSION", 174), patch.object(h, "_solve") as solve:
            def solver(view, seed, *, confirm):
                jam = ("ALL_IN", view.ceiling)
                check = ("CHECK", 0)
                return [check, jam], check, dict(input_sha256=str(seed), seed=seed,
                                                 review=dict(confirm=confirm), predicted_call=.5,
                                                 prediction_paths=24)

            solve.side_effect = solver
            for repeat in (False, True):
                report = h.run(repeat=repeat, confirm=repeat)
                seed = h.REPEAT_SEED if repeat else h.SEED
                self.assertEqual(report["rows"][0]["seed"], seed)
                if not repeat:
                    del report["direction"]  # Legacy first-run archive.
                path = Path(root)/f"{seed}.json"
                h.batch115.publish(path, report)
                replay = h.verify(path)
                self.assertEqual(replay["zero_direction_errors"], report["zero_direction_errors"])
                report["zero_direction_errors"] = not report["zero_direction_errors"]
                forged = Path(root)/f"forged-{seed}.json"
                h.batch115.publish(forged, report)
                with self.assertRaises(ValueError):
                    h.verify(forged)
