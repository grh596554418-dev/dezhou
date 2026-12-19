from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase

from poker_ai_pro.g54.poker_math.ledger import Action, build_ledger
from poker_ai_pro.offline_review.ranges import ledger_route
from poker_ai_pro.postprior70 import prior
from poker_ai_pro.ranges78 import postflop_contexts, action_likelihood
from tests.spots55 import _build
from tests.test_ranges75 import inputs


def contexts(record):
    bound, route, positions = inputs(record)
    return route, postflop_contexts(bound, route, positions)


PREFLOP = [(4, 18), (1, 18), (2, 18), (3, 18)]
BOARD = ("Jh", "8h", "2d")


class ObservedPostflop(TestCase):
    def test_each_price_and_reopened_action_matches_forward_prior(self):
        lines = dict(preflop=PREFLOP, flop=[(2, 24), (3, 24), (4, 66), (1, 66), (2, 66), (3, 66)])
        r = _build("raised", 4, 2, "turn", lines)
        route, contexts_by_index = contexts(r)
        self.assertEqual(list(contexts_by_index), list(range(4, 10)))
        expected = [
            ("SB", 0, 0, 6, 0, 0, None, 84, 579, False),
            ("BB", 24, 24, 48, 0, 1, (24, 84, 2), 108, 579, False),
            ("UTG", 24, 24, 48, 1, 1, (24, 84, 2), 132, 579, False),
            ("BTN", 66, 66, 108, 0, 2, (42, 132, 4), 198, 579, False),
            ("SB", 42, 66, 108, 1, 2, (42, 132, 4), 264, 555, False),
            ("BB", 42, 66, 108, 2, 2, (42, 132, 4), 306, 555, True),
        ]
        for index, values in enumerate(expected, 4):
            context = dict(zip(("position", "due", "call", "minimum", "callers", "raises", "facing",
                                "total", "stack", "last"), values), active=4, bb=6)
            self.assertEqual(contexts_by_index[index], context)
            kind = route[index].kind
            probability = action_likelihood(kind, contexts_by_index[index], BOARD)
            for cards in (("Js", "Jd"), ("Th", "9h"), ("7s", "2c")):
                forward, _ = prior(BOARD, cards, **context)
                self.assertEqual(probability(cards), forward[1 if kind == "call" else 2])
                self.assertGreater(probability(cards), 0)

    def test_street_reset_and_partial_call_with_prior_investments(self):
        lines = dict(preflop=PREFLOP, flop=[(2, 30), (3, 30), (4, None), (1, 30)],
                     turn=[(2, 100), (3, 20)])
        r = _build("turn", 4, 1, "turn", lines, {3: 71})
        _, c = contexts(r)
        self.assertNotIn(6, c)
        self.assertEqual((c[7]["active"], c[7]["last"]), (3, True))
        self.assertEqual((c[8]["total"], c[8]["call"], c[8]["raises"], c[8]["minimum"]), (174, 0, 0, 6))
        self.assertEqual(c[9], dict(position="BB", due=20, call=20, minimum=None,
                                    active=3, callers=0, raises=1, facing=(20, 174, 2),
                                    total=194, stack=20, last=False, bb=6))

    def test_already_covered_seat_has_zero_extra_pressure(self):
        lines = dict(preflop=[(s, 18) for s in (4, 5, 1, 2, 3)], flop=[(2, 50), (3, 150), (4, 20)])
        _, c = contexts(_build("covered", 5, 5, "flop", lines, {4: 41}))
        self.assertEqual((c[7]["due"], c[7]["total"], c[7]["facing"]), (20, 145, (0, 125, 3)))
        self.assertIsNone(c[7]["minimum"])

    def test_cumulative_short_raises_and_all_in_seats(self):
        for target, minimum in ((33, None), (40, 60)):
            lines = dict(preflop=PREFLOP, flop=[(2, 20), (3, 26), (4, target), (1, target), (2, target)])
            r = _build("short", 4, 2, "turn", lines, {3: 47, 4: target+21})
            _, c = contexts(r)
            self.assertEqual(c[8]["minimum"], minimum)
            self.assertEqual((c[8]["due"], c[8]["last"], c[8]["active"]), (target-20, True, 4))

    def test_lone_funded_responder_cannot_raise(self):
        stacks = {1: 180, 2: 81}
        ledger = build_ledger(stacks, 1, 2, [Action(street, seat, "wager", amount, "incremental")
            for street, seat, amount in (("preflop", 1, 15), ("preflop", 2, 12),
                                         ("flop", 2, 60), ("flop", 1, 60))])
        bound = SimpleNamespace(ledger=ledger, snapshot=SimpleNamespace(starting_stacks=stacks))
        c = postflop_contexts(bound, ledger_route(ledger.entries), {1: "SB", 2: "BB"})
        self.assertEqual((c[3]["last"], c[3]["stack"], c[3]["minimum"]), (True, 159, None))
        with self.assertRaises(ValueError):
            action_likelihood("raise", c[3], BOARD)

    def test_own_sizing_and_future_board_do_not_rewrite_observed_decisions(self):
        observed = []
        for size, turn_card in ((12, "Ac"), (100, "4c")):
            lines = dict(preflop=PREFLOP, flop=[(2, 0), (3, size), (4, size), (1, size), (2, size)])
            r = _build("prefix", 4, 2, "turn", lines)
            r["input_snapshot"]["state"]["visible_cards"][-1] = turn_card
            route, c = contexts(r)
            observed.append([action_likelihood(route[i].kind, c[i], BOARD)(("Jc", "8d")) for i in (4, 5, 6)])
        self.assertEqual(observed[0][:2], observed[1][:2])
        self.assertNotEqual(observed[0][2], observed[1][2])

    def test_evidence_mismatch_or_incomplete_prefix_is_rejected(self):
        r = _build("bad", 4, 3, "flop", dict(preflop=PREFLOP, flop=[(2, 30)]))
        bound, route, positions = inputs(r)
        for altered in (route[:-1], route+route[-1:], route[:-1]+(replace(route[-1], amount=24),),
                        route[:-1]+(replace(route[-1], pot_before=85),)):
            with self.assertRaises(ValueError):
                postflop_contexts(bound, altered, positions)
