import unittest
from dataclasses import replace

from poker_ai_pro.live_profiles import LiveProfile, live_adjustments, size_band, texture
from poker_ai_pro.offline_review.ranges import RouteAction
from poker_assistant import river_call_equity


class LiveProfileTests(unittest.TestCase):
    def test_same_river_changes_range_and_equity_with_sufficient_evidence(self):
        hero = ("Ah", "Th")
        board = ("As", "7d", "2c", "4h", "9d")
        route = (RouteAction("preflop", 9, "raise", 24, 36),
                 RouteAction("flop", 9, "bet", 45, 81),
                 RouteAction("turn", 9, "bet", 90, 171),
                 RouteAction("river", 9, "bet", 220, 351))
        samples = tuple((i, "river", "bet", "CO", texture(board), size_band(220, 6),
                         (("preflop", "raise"), ("flop", "bet"), ("turn", "bet")), 2) for i in range(5))
        profile = LiveProfile("VPIP 20/60 | PFR 15/60",
                              (("flop_cbet", "CO", 3, 20), ("turn_barrel", "CO", 2, 14)), samples, 6)
        positions = ((9, "CO"),)
        baseline, _ = river_call_equity(hero, board, 9, route, profile.label, 220, 351, positions)
        adjusted, used = river_call_equity(hero, board, 9, route, profile, 220, 351, positions)
        self.assertLess(adjusted, baseline)
        self.assertTrue({"flop_cbet@CO", "turn_barrel@CO", "reveal@river"}.issubset({m for m, _, _ in used}))
        factors, evidence = live_adjustments(route, board, {9: replace(profile, metrics=(), reveals=samples[:4])},
                                             dict(positions))
        self.assertEqual((factors, evidence), ({}, {}))

    def test_first_raise_uses_prior_limp_and_does_not_use_incomplete_route(self):
        profile = LiveProfile("", (("limper_fold_to_first_raise", None, 17, 20),), (), 6)
        line = (RouteAction("preflop", 9, "call", 6, 36),
                RouteAction("preflop", 2, "raise", 24, 42),
                RouteAction("preflop", 9, "call", 18, 66))
        factors, used = live_adjustments(line, (), {9: profile})
        self.assertLess(factors[2][0], factors[2][2])
        self.assertEqual(used[9, "limper_fold_to_first_raise"], (17, 20))
        incomplete = line[:2] + (RouteAction("preflop", None, "unknown"), line[-1])
        self.assertEqual(live_adjustments(incomplete, (), {9: profile}), ({}, {}))
