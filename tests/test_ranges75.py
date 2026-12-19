from dataclasses import replace
from unittest import TestCase

from poker_ai_pro import prebase73
from poker_ai_pro.base73 import run
from poker_ai_pro.g54.p1_engine import bind_input
from poker_ai_pro.g54.p1_rules import derive_limits
from poker_ai_pro.g54.state import TableState
from poker_ai_pro.g54_conditioning import adjusted_weights, as_route
from poker_ai_pro.offline_review.ranges import likelihood, strength
from poker_ai_pro.ranges75 import preflop_contexts
from poker_ai_pro.seat_rules import positions_by_seat
from tests.spots55 import _build


HANDS = {("Jc", "Td"): 1, ("Js", "Ts"): 1, ("Ad", "Ac"): 1, ("7s", "2c"): 1}


def inputs(record):
    snap = record["input_snapshot"]
    state = TableState(**{k: tuple(v) if isinstance(v, list) else v for k, v in snap["state"].items()})
    replay = snap["replay"]
    bound = bind_input(state, replay)
    derive_limits(bound)
    order = replay["legal_rule_profile"]["clockwise_dealt_seats"]
    positions = positions_by_seat(state.dealer, order, ring=order, heads_up_button="SB")
    route = as_route(replay["panel_route"], state.street, replay["frame"])
    return bound, route, positions


def posterior(record, seat, *, item=None, use_route=True):
    bound, route, positions = inputs(record)
    return adjusted_weights(HANDS, bound.state.visible_cards, seat, positions, route,
                            item or {}, (True, use_route), bound.ledger.big_blind, lambda: None,
                            preflop=preflop_contexts(bound, route, positions))


def contrast(size, *, short=False):
    return _build("contrast", 9, 6, "preflop", dict(preflop=[(4, size), (5, 30 if short else size)]),
                  {5: 33} if short else None)


class PreflopRanges(TestCase):
    def assertDistribution(self, result, expected):
        self.assertEqual(result, {h: max(1, round(10_000_000 * v / sum(expected.values())))
                                  for h, v in expected.items()})

    def test_observed_call_inverts_same_prior_open_has_no_size_likelihood(self):
        opens, callers = [], []
        for size in (30, 60, 240, 597):
            record = contrast(size)
            expected = {h: prebase73.prior(
                h, position="UTG+1", due=size, call=size, minimum=2*size-6 if size < 300 else None,
                active=9, callers=0, raises=1, facing=(size-6, 36, 4), total=36+size, stack=597,
                last=False, bb=6, all_in=size == 597)[1][1] for h in HANDS}
            self.assertDistribution(posterior(record, 5)[0], expected)
            q = run(record, refine=False, samples=4)
            opens.append(q["ranges"][4]["updated_mass"])
            callers.append(q["ranges"][5]["updated_mass"])
            self.assertFalse(q["ranges"][4]["route"][0]["preflop"]["own_raise_size_modeled"])
            self.assertEqual(q["ranges"][5]["route"][0]["preflop"]["due"], size)
        self.assertTrue(all(x == opens[0] for x in opens))
        self.assertNotEqual(callers[0], callers[1])
        self.assertEqual(posterior(record, 5, use_route=False)[0], HANDS)

    def test_short_call_sees_only_its_price(self):
        short = [posterior(contrast(size, short=True), 5) for size in (30, 60, 597)]
        context = short[0][1]["route"][0]["preflop"]
        for weights, audit in short[1:]:
            self.assertEqual(short[0][0], weights)
            self.assertEqual(audit["route"][0]["preflop"], context)
        self.assertEqual((context["due"], context["total"], context["facing"], context["minimum"]),
                         (30, 66, (24, 36, 4), None))

    def test_second_response_uses_cumulative_reopening_and_closes_action(self):
        for size, minimum in ((33, None), (34, 48)):
            pre = [(4, 20), (1, 26), (2, size), (3, size), (4, size)]
            r = _build("short", 4, 3, "flop", dict(preflop=pre), {1: 29, 2: size+3})
            weights, audit = posterior(r, 4)
            self.assertEqual(len(audit["route"]), 2)
            context = audit["route"][1]["preflop"]
            self.assertEqual((context["minimum"], context["due"], context["call"], context["raises"],
                              context["callers"], context["last"]), (minimum, size-20, size, 3, 1, True))
            expected = {h: prebase73.prior(
                h, position="UTG", due=6, call=6, minimum=12, active=4, callers=0, raises=0,
                facing=None, total=21, stack=597, last=False, bb=6, all_in=False)[1][2]
                * prebase73.prior(
                    h, position="UTG", due=size-20, call=size, minimum=minimum, active=4,
                    callers=1, raises=3, facing=(size-26, 67, 2), total=58+2*size, stack=577,
                    last=True, bb=6, all_in=True)[1][1] for h in HANDS}
            self.assertDistribution(weights, expected)

    def test_blind_squeeze_and_prior_callers(self):
        line = [(4, 30), (5, 30), (6, None), (1, 30), (2, 90), (3, None)]
        r = _build("squeeze", 6, 4, "preflop", dict(preflop=line))
        expected = {h: prebase73.prior(
            h, position="SB", due=27, call=30, minimum=54, active=5, callers=2, raises=1,
            facing=(24, 27, 4), total=117, stack=594, last=False, bb=6, all_in=False)[1][2] for h in HANDS}
        self.assertDistribution(posterior(r, 2)[0], expected)
        # Raw raise-to chips include the blind, ledger increments exclude it.
        replay = r["input_snapshot"]["replay"]
        replay["actions"][4].update(semantics="raise_to", amount=90)
        replay["panel_route"][4]["amount"] = 90
        self.assertDistribution(posterior(r, 2)[0], expected)

    def test_free_big_blind_after_limpers(self):
        line = [(1, 6), (2, 6), (3, 6)]
        r = _build("limp", 3, 2, "flop", dict(preflop=line))
        weights, audit = posterior(r, 3)
        expected = {h: prebase73.plan(
            h, position="BB", bb=6, high=6, committed=6, stack=591, pot=27, active=3,
            raises=0, callers=2, minimum=12, maximum=597, last=True)["mass"]["passive"] for h in HANDS}
        self.assertDistribution(weights, expected)
        self.assertFalse(audit["route"][0]["preflop"]["uses_price"])

    def test_across_streets_only_visible_board_at_each_action(self):
        pre = [(4, 30), (1, 30), (2, 30), (3, 30)]
        flop = _build("first", 4, 2, "flop", dict(preflop=pre))
        before, audit = posterior(flop, 1)
        flop["input_snapshot"]["state"]["visible_cards"] = ["As", "9s", "5d"]
        self.assertEqual(posterior(flop, 1), (before, audit))
        turn = _build("later", 4, 2, "turn", dict(preflop=pre, flop=[(2, 0), (3, 0), (4, 0), (1, 0)]))
        weights, updated = posterior(turn, 1)
        self.assertEqual(audit["route"], updated["route"][:1])
        _, route, _ = inputs(turn)
        expected = {h: prebase73.prior(
            h, position="BTN", due=30, call=30, minimum=54, active=4, callers=0, raises=1,
            facing=(24, 21, 4), total=51, stack=597, last=False, bb=6, all_in=False)[1][1]
            * float(likelihood(route[-1], strength(h, ("Jh", "8h", "2d")), None)) for h in HANDS}
        self.assertDistribution(weights, expected)
        turn["input_snapshot"]["state"]["visible_cards"][-1] = "As"
        self.assertEqual(posterior(turn, 1)[0], weights)

    def test_reveal_still_applied_after_action_likelihood(self):
        r = contrast(30)
        item = dict(status="PASSED_TO_ENGINE", opportunities=(),
                    modeled_reveals=[(i, "preflop", "call", "UTG+1", (0, 0), 1, (), 0) for i in range(5)])
        plain, _ = posterior(r, 5)
        shifted, audit = posterior(r, 5, item=item)
        self.assertGreater(shifted["7s", "2c"], plain["7s", "2c"])
        self.assertEqual(audit["adopted_reveal_hand_ids"], {"preflop:2": list(range(5))})
        self.assertFalse(audit["route"][0]["preflop"]["history_response_mix"])

    def test_bad_evidence_rejected(self):
        bound, route, positions = inputs(contrast(30))
        for altered in (route[:1], route + route, (route[0], replace(route[1], amount=60)),
                        (route[0], replace(route[1], pot_before=36)),
                        (route[0], replace(route[1], kind="raise"))):
            with self.assertRaises(ValueError):
                preflop_contexts(bound, altered, positions)
