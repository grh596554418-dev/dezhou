"""A synthetic two-player flop decision for the offline panel and regression tests."""

from ..poker_math.examples import MAIN_FIRST, SYNTHETIC_EXTRAS
from ..observation import Field, Observation
from dataclasses import asdict

BOARD = ["2c", "7d", "9h"]
HERO = ["8c", "Tc"]


def scenario():
    call = {"street": "flop", "seat": 1, "kind": "wager", "amount": 12,
            "semantics": "incremental"}
    extras = [asdict(account) for account in SYNTHETIC_EXTRAS]

    def branch(label, weight, board, actions):
        return {"label": label, "weight": weight, "board": board, "actions": actions,
                "holes": {"1": HERO, "2": ["Ad", "Ah"]}, "extras": extras}

    return {
        "source_sha256": "synthetic", "frame": 1, "table": "SYNTHETIC",
        "range_model": False,
        "hero_seat": 1, "dealer": 1, "hero_cards": HERO, "board": BOARD,
        "squid_context": {"squid.remaining": 0, "squid.seat.2": "absent"},
        "stacks": {"1": 100, "2": 100}, "small_blind": 1, "big_blind": 2,
        "actions": [
            {"street": "preflop", "seat": 1, "kind": "wager", "amount": 3, "semantics": "incremental"},
            {"street": "flop", "seat": 2, "kind": "wager", "amount": 12, "semantics": "incremental"},
        ],
        "policies": [asdict(MAIN_FIRST)],
        "candidates": {
            "call": [branch("win", 1, BOARD+["Js", "Qc"], [call]),
                     branch("lose", 1, BOARD+["3s", "Qc"], [call])],
            "fold": [branch("fold", 1, BOARD, [{"street": "flop", "seat": 1, "kind": "fold"}])],
        },
    }


def observation(index, stamp):
    fields = {"table_id": "SYNTHETIC", "dealer": 1, "pot.total": 30, "hero.to_act": True,
              "squid.remaining": 0, "squid.seat.2": "absent"}
    fields.update({f"board.{seat}": value for seat, value in enumerate(BOARD+[False, False], 1)})
    fields.update({f"hero.{seat}": value for seat, value in enumerate(HERO, 1)})
    fields.update({f"seat.{seat}.bet": 12 if seat == 2 else 0 for seat in range(1, 10)})
    if index == 2:
        fields["seat.2.bet"] = None
    if index == 3:
        fields["hero.to_act"] = False
    return Observation(f"demo:{index}", "demo", stamp, "synthetic",
                       {key: Field(value, .54 if index == 1 and key == "seat.2.bet" else 1.,
                                   reason="synthetic_label") for key, value in fields.items()})
