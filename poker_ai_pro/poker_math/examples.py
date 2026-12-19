"""Auditable synthetic examples with explicit candidate assumptions."""

from dataclasses import asdict, replace
from fractions import Fraction

from .equity import Combo, equity
from .ledger import Action, build_ledger
from .settlement import EXTRA_KINDS, ExtraAccount, ScenarioRules, settle
from .value import Branch, incremental_ev, single_pool_call


SYNTHETIC_EXTRAS = tuple(ExtraAccount(kind, "not_applicable", "synthetic fixture without external transfers")
                         for kind in EXTRA_KINDS)
MAIN_FIRST = ScenarioRules("synthetic flop-seen/contested/floor/main-first",
                           "flop_seen", "eligible_contested", "floor", "main_first")


def record(ledger, **options):
    return {"ledger": asdict(ledger), "result": asdict(settle(ledger, **options))}


def walk(size):
    ledger = build_ledger({seat: 100 for seat in range(1, size+1)}, 1, 2,
                          tuple(Action("preflop", seat, "fold") for seat in range(3, size+1))
                          + (Action("preflop", 1, "fold"),), closed=True)
    return record(ledger, board=(), rules=MAIN_FIRST, extras=SYNTHETIC_EXTRAS)


def side_pots():
    ledger = build_ledger({1: 63, 2: 123, 3: 223, 4: 303}, 1, 2, (
        Action("preflop", 3, "wager", 220, "raise_to"),
        Action("preflop", 4, "wager", 300, "raise_to"),
        Action("preflop", 1, "wager", 57, "incremental"),
        Action("preflop", 2, "wager", 114, "incremental"),
    ), closed=True)
    board = ("2c", "7d", "9h", "Js", "Qc")
    hands = {1: ("8c", "Tc"), 2: ("Qd", "Qh"), 3: ("Ad", "Ah"), 4: ("Kd", "Kh")}
    return {"board": board, "holes": hands,
            **record(ledger, board=board, holes=hands, rules=MAIN_FIRST, extras=SYNTHETIC_EXTRAS),
            "proportional_candidate": asdict(settle(
                ledger, board=board, holes=hands, extras=SYNTHETIC_EXTRAS,
                rules=replace(MAIN_FIRST, label="synthetic proportional allocation", allocation="proportional"))),
            "unknown_policy": asdict(settle(ledger, board=board, holes=hands))}


def odd_chip():
    ledger = build_ledger({1: 100, 2: 100, 3: 100}, 1, 2, (
        Action("preflop", 3, "fold"),
        Action("preflop", 1, "wager", 3, "incremental"),
        Action("preflop", 2, "check"),
    ), closed=True)
    rules = ScenarioRules("synthetic flop-seen/floor/clockwise odd chip",
                          "flop_seen", "eligible_contested", "floor", "main_first", "clockwise_after_button")
    board = ("As", "Ks", "Qs", "Js", "Ts")
    hands = {1: ("5h", "5d"), 2: ("2h", "3d")}
    return {"board": board, "holes": hands, "button": 3,
            **record(ledger, board=board, holes=hands, rules=rules, button=3, extras=SYNTHETIC_EXTRAS)}


def call_case():
    stacks = {1: 100, 2: 100}
    prefix = (Action("preflop", 1, "wager", 3, "incremental"),
              Action("flop", 2, "wager", 12, "incremental"))
    cutoff = len(build_ledger(stacks, 1, 2, prefix).entries)
    call = build_ledger(stacks, 1, 2, (*prefix, Action("flop", 1, "wager", 12, "incremental")), closed=True)
    fold = build_ledger(stacks, 1, 2, (*prefix, Action("flop", 1, "fold")), closed=True)
    board = ("2c", "7d", "9h", "Js", "Qc")
    win = {1: ("8c", "Tc"), 2: ("Ad", "Ah")}
    lose = {1: win[2], 2: win[1]}

    def branch(label, ledger, holes):
        settled = settle(ledger, board=board, holes=holes, rules=MAIN_FIRST, extras=SYNTHETIC_EXTRAS)
        return Branch(label, Fraction(1), ledger, settled, cutoff)

    branches = (branch("win", call, win), branch("lose", call, lose))
    return {"board": board, "decision_index": cutoff, "call_branches": [asdict(row) for row in branches],
            "call": asdict(incremental_ev("call", 1, branches)),
            "fold": asdict(incremental_ev("fold", 1, (branch("fold", fold, win),))),
            "closed_single_pool_check": single_pool_call(12, 41, Fraction(1, 2))}


def all_examples():
    ranges = {1: (Combo(("As", "Ah")),), 2: (Combo(("Kd", "Kh")),)}
    turn = ("2c", "3d", "7s", "9h")
    return {
        "walk_9": walk(9), "walk_8": walk(8), "three_pools": side_pots(), "odd_chip": odd_chip(),
        "call": call_case(),
        "turn_equity_exact": asdict(equity(turn, ranges)),
        "turn_equity_seeded": asdict(equity(turn, ranges, method="sample", samples=2000, seed=293)),
    }
