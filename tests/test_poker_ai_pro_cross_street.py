import unittest
from fractions import Fraction

from poker_ai_pro.observation import Field, Observation
from poker_ai_pro.offline_review.observed_route import ObservedRoute
from poker_ai_pro.offline_review.ranges import RouteAction, estimate_ranges
from poker_ai_pro.offline_review.review import condition_first_raise, decision_prefix
from poker_ai_pro.poker_math.value import Branch
from poker_ai_pro.state import TableState


class CrossStreetTests(unittest.TestCase):
    def test_conditional_history_uses_the_role_and_stops_after_another_raise(self):
        prefix = (RouteAction("preflop", 2, "call"), RouteAction("preflop", 4, "raise"))
        future = [(RouteAction("preflop", 2, kind),) for kind in ("fold", "call")]
        branches = [Branch(label, Fraction(1, 2), None, None, 0) for label in ("fold", "continue")]
        evidence = [(i, 1, "fold" if i < 5 else "call") for i in range(15)]
        priors = {2: {"first_raise": {"limper": evidence}}}
        adjusted, report = condition_first_raise(branches, future, prefix, 3, priors, 1)
        self.assertEqual([branch.weight for branch in adjusted], [Fraction(9, 23), Fraction(14, 23)])
        self.assertEqual((report["hits"], report["samples"], report["role"]), (5, 15, "limper"))
        later = [(RouteAction("preflop", 1, "raise"), *actions) for actions in future]
        self.assertEqual(condition_first_raise(branches, later, prefix, 3, priors, 1), (branches, None))
        self.assertEqual(condition_first_raise(branches, future, prefix[1:], 3, priors, 1), (branches, None))

    def test_actions_after_decision_including_same_street_are_excluded(self):
        data = {"frame": 120, "actions": [
            {"frame": 30, "street": "preflop", "seat": 2, "kind": "check"},
            {"frame": 58, "street": "flop", "kind": "unknown"},
            {"frame": 120, "street": "river", "seat": 2, "kind": "wager", "amount": 20,
             "semantics": "incremental"},
            {"frame": 121, "street": "river", "seat": 1, "kind": "fold"},
        ], "showdown": {"2": ["As", "Ad"]}}
        prefix, unknown, evidence = decision_prefix(data)
        self.assertEqual([row.kind for row in prefix], ["check", "wager"])
        self.assertEqual([row.sequence for row in unknown], [2])
        self.assertEqual(evidence, ((1, "30"), (3, "120")))

    def test_route_updates_each_street_and_resets_on_table_change(self):
        feed = ObservedRoute()

        def update(i, street, bets, pot, table="test", hand="demo:1"):
            frame = Observation(str(i), "clip", i, "h5", {"table_id": Field(table, .99)})
            feed.update(frame, TableState(i, "ok", evidence=str(i), hand_id=hand, table_id=table,
                                          street=street, contributions=tuple(bets), pot=pot))

        update(1, "preflop", [3, 6], 15)
        update(2, "preflop", [6, 6], 18)
        update(3, "flop", [0, 0], 18)
        update(4, "flop", [0, 12], 30)
        update(5, "flop", [36, 12], 66)
        update(6, "turn", [0, 0], 90)
        self.assertEqual([r.kind for r in feed.actions if r.seat], ["call", "bet", "raise"])
        self.assertTrue(any(r.kind == "unknown" for r in feed.actions))
        update(7, "preflop", [3, 6], 15, table="new", hand="demo:2")
        self.assertEqual([r.kind for r in feed.actions], ["unknown"])

    def test_identity_history_changes_posterior_but_not_action_order(self):
        hero, board = ("Td", "Jd"), ("5s", "Jc", "4c")
        route = (RouteAction("preflop", 2, "call", 3, 15),
                 RouteAction("flop", 2, "bet", 30, 18))
        support = {2: {("As", "Ad"), ("8c", "6c")}}
        tight, reports = estimate_ranges(hero, board, [2], route, {2: {"vpip": (3, 40)}}, support)
        loose, _ = estimate_ranges(hero, board, [2], route, {2: {"vpip": (30, 40)}}, support)
        self.assertNotEqual(tight, loose)
        self.assertEqual(reports[0]["history"], {"vpip": (3, 40)})
        self.assertEqual([step["action"] for step in reports[0]["steps"]], list(route))
        self.assertEqual(sum(tight[2].values()), 1)
