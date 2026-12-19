"""Same-frame action order is conditional on a complete ledger and physical queue."""
from copy import deepcopy
from unittest import TestCase

from poker_ai_pro.live_g54 import opening_prefix, resolve_equal_price_ties
from poker_ai_pro.rapid_actions87 import resolve_rapid_actions
from poker_ai_pro.replay_actions import observed_route
from poker_ai_pro.seat_rules import after, blind_seats


def row(frame, bets, labels, *, unit=3, street="preflop", spent=0, stacks=None):
    n = len(bets)
    base = n*(unit+spent)
    stacks = stacks or [100]*n
    return dict(frame=frame, street=street, board=() if not spent else ("Ac", "Ks", "7d"),
                capture_ns=frame*500_000_000, contributions=tuple(bets)+(0,)*(9-n),
                pot=base+sum(bets), collected=base, action_labels=tuple(labels)+(None,)*(9-n),
                stack_candidates=tuple(v-spent-b for v, b in zip(stacks, bets))+(None,)*(9-n))


def resolve(rows, unit=3, dealer=3, n=5, edit=None):
    positions = set(range(1, n+1))
    sb, bb = blind_seats(dealer, positions)
    prefix = opening_prefix(rows[0], after(dealer, positions), sb, bb, unit)
    seen = observed_route(rows, dealer, recover_unlabeled=True, dealt=positions)
    events, ties = resolve_equal_price_ties(seen["actions"], seen["unordered_frames"], positions, dealer, bb)
    if edit:
        edit(events)
    before = deepcopy((rows, events, ties))
    fixed, remaining = resolve_rapid_actions(rows, events, ties, positions, dealer, unit, rows[0], prefix)
    if before != (rows, events, ties):
        raise AssertionError("Source evidence was changed")
    return fixed, remaining


def opening(unit=3, stacks=None):
    return row(1, [2*unit, unit, 0, 0, 0], [None]*5, unit=unit, stacks=stacks)


class RapidActions87(TestCase):
    def test_raise_call_and_fold_preserve_raw_event_basis_and_pot(self):
        for unit in (2, 3):
            for first in ("raise", "call"):
                target = 6*unit
                end = row(2, [2*unit, target, 0, target, target if first=="raise" else 2*unit],
                          [None, "call", "fold", "call" if first=="raise" else "raise", first], unit=unit)
                events, remaining = resolve([opening(unit), end], unit)
                self.assertFalse(remaining)
                block = [e for e in events if e["frame"] == 2]
                self.assertEqual([e["seat"] for e in block], [5, 4, 3, 2])
                self.assertEqual([e["amount"] for e in block],
                                 [target if first=="raise" else 2*unit, target, 0, target-unit])
                pot = opening(unit)["pot"]
                for e in block:
                    self.assertIn("action_text+rapid87_stack_pot_from_1", e["basis"])
                    self.assertEqual((e["pot_before"], e["prior_money_frame"], e["money_frame"]), (pot, 1, 2))
                    pot += e["amount"]
                self.assertEqual(pot, end["pot"])

    def test_reraise_after_prior_raise_and_short_all_in(self):
        for ceiling, target, ok in ((100, 30, True), (100, 24, False), (24, 24, True)):
            stacks = [100,100,100,ceiling,100]
            prior = row(2, [6,3,0,0,18], [None]*4+["raise"], stacks=stacks)
            end = row(3, [6,3,target,target,18], [None,None,"call","raise","raise"], stacks=stacks)
            events, ties = resolve([opening(stacks=stacks), prior, end])
            self.assertEqual(not ties, ok)
            if ok:
                self.assertEqual([e["seat"] for e in events[-2:]], [4, 3])

    def test_prefix_calls_and_fold_already_visible_on_entry(self):
        first = row(1, [6,3,0,0,6], [None,None,None,"fold","call"])
        end = row(2, [6,18,18,0,6], [None,"call","raise","fold","call"])
        events, ties = resolve([first, end])
        self.assertFalse(ties)
        self.assertEqual([(e["seat"], e["amount"]) for e in events], [(3,18), (2,15)])

    def test_postflop_requires_closed_preflop_and_same_board(self):
        calls = row(2, [6]*5, [None]+["call"]*4)
        option = row(3, [6]*5, ["check"]+["call"]*4)
        flop = row(4, [0]*5, [None]*5, street="flop", spent=6)
        end = row(5, [12,12,0,0,0], ["call","bet",None,None,None], street="flop", spent=6)
        events, ties = resolve([opening(), calls, option, flop, end])
        self.assertFalse(ties)
        self.assertEqual([e["seat"] for e in events[-2:]], [2, 1])
        self.assertTrue(resolve([opening(), calls, flop, end])[1])
        self.assertTrue(resolve([opening(), calls, option, flop, dict(end, board=("As","Ks","7d"))])[1])

    def test_overwritten_earlier_actions_or_skipped_seat_are_ambiguous(self):
        heads_up = [row(1, [3,6], [None,None]), row(2, [36,36], ["raise","call"])]
        self.assertEqual(resolve(heads_up, dealer=1, n=2)[1], {2})
        incomplete = row(2, [6,3,18,0,18], [None,None,"call",None,"raise"])
        self.assertEqual(resolve([opening(), incomplete])[1], {2})
        wrong_price = row(2, [6,3,0,12,18], [None,None,None,"call","raise"])
        self.assertEqual(resolve([opening(), wrong_price])[1], {2})

    def test_gaps_wrong_money_missing_stacks_and_existing_conflicts(self):
        end = row(2, [6,3,0,18,18], [None,None,None,"call","raise"])
        for bad in (dict(end, frame=3), dict(end, capture_ns=2_500_000_000), dict(end, pot=end["pot"]+1),
                    dict(end, collected=10), dict(end, stack_candidates=(None,)*9),
                    dict(end, stack_candidates=(94,97,100,82,83,None,None,None,None)),
                    dict(end, stack_candidates=(93,97,100,82,82,None,None,None,None))):
            self.assertTrue(resolve([opening(), bad])[1])
        for attrs in ({"amount": 1}, {"money_frame": 4}, {"street_total": 6}, {"kind": "bet"}):
            self.assertTrue(resolve([opening(), end], edit=lambda events: events[-1].update(attrs))[1])

    def test_later_unresolved_block_aborts_all_changes(self):
        first = row(2, [6,3,0,18,18], [None,None,None,"call","raise"])
        bad = row(3, [6,24,24,18,18], [None,"call","raise","call","raise"])
        events, ties = resolve([opening(), first, bad])
        self.assertEqual(ties, {2,3})
        self.assertFalse(any("rapid87" in event["basis"] for event in events))
