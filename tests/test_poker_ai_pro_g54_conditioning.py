from dataclasses import asdict
from unittest import TestCase

from poker_ai_pro.g54_conditioning import adjusted_weights, as_route
from poker_ai_pro.offline_review.ranges import RouteAction


class G54ConditioningTests(TestCase):
    def test_later_or_unordered_money_cannot_condition_earlier_decision(self):
        route = [RouteAction("preflop", 9, "call", 6, 36, "1:2:confirmed", 1),
                 RouteAction("flop", 9, "bet", 30, 48, "4:6:late_amount", 2),
                 RouteAction("river", 9, "bet", 90, 135, "4:4:wrong_street", 3)]
        result = as_route([asdict(e) for e in route], "flop", 5)
        self.assertEqual(result, (route[0],))

    def test_unknown_identity_has_baseline_without_route_and_route_only_is_seat_bound(self):
        board = ("As", "7d", "2c", "4h", "9d")
        weights = {("2h","3h"): 1, ("Ac","Ad"): 1}
        route = (RouteAction("river", 9, "bet", 60, 55, "1:1:confirmed", 1),)
        baseline, audit = adjusted_weights(weights, board, 9, {}, route, {}, (True,False), 6, lambda:None)
        self.assertEqual(baseline,weights)
        self.assertEqual(audit["opportunities"],{})
        revised, audit = adjusted_weights(weights, board, 9, {}, route, {}, (True,True), 6, lambda:None)
        self.assertGreater(revised["Ac","Ad"],revised["2h","3h"])
        self.assertEqual(audit["route"][0]["sequence"],1)
        other, _ = adjusted_weights(weights, board, 8, {}, route, {}, (True,True), 6, lambda:None)
        self.assertEqual(other,weights)
