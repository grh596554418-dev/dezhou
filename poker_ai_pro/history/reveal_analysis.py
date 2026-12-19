from collections import Counter

from ..poker_math.cards import RANKS, best_rank
from .reviewed import STREETS


CATEGORIES = ("high_card", "one_pair", "two_pair", "three_of_a_kind", "straight",
              "flush", "full_house", "four_of_a_kind", "straight_flush")
INVESTMENTS = {"blind", "post", "call", "bet", "raise", "allin", "all_in"}


def hand_class(hole):
    high, low = sorted(hole, key=lambda card: RANKS.index(card[0]), reverse=True)
    suffix = "" if high[0] == low[0] else "s" if high[1] == low[1] else "o"
    return high[0] + low[0] + suffix


def street_strength(hole, board):
    if not board:
        return {"starting_hand": hand_class(hole)}
    rank = best_rank((*board, *hole))
    category = CATEGORIES[rank[0]]
    result = {"made_hand": category, "detail": category, "draws": []}
    private_ranks = {RANKS.index(card[0])+2 for card in hole}
    public_ranks = {RANKS.index(card[0])+2 for card in board}
    if len(board) == 5 and rank == best_rank(board):
        result["detail"] = "board_plays"
    elif rank[0] == 1:
        paired = rank[1]
        if paired in private_ranks and len(private_ranks) == 1:
            result["detail"] = ("overpair" if paired > max(public_ranks) else
                                "underpair" if paired < min(public_ranks) else "pocket_pair_below_top")
        elif paired in private_ranks and paired in public_ranks:
            index = sorted(public_ranks, reverse=True).index(paired)
            result["detail"] = "top_pair" if index == 0 else "bottom_pair" if paired == min(public_ranks) else "middle_pair"
            result["kicker"] = next(card[0] for card in hole if RANKS.index(card[0])+2 != paired)
        else:
            result["detail"] = "board_pair"
    elif rank[0] == 3 and rank[1] in private_ranks:
        result["detail"] = "set" if len(private_ranks) == 1 else "trips"

    if len(board) < 5:
        suits = Counter(card[1] for card in (*board, *hole))
        private_suits = {card[1] for card in hole}
        if any(suits[suit] == 4 for suit in private_suits):
            result["draws"].append("flush_draw")
        elif len(board) == 3 and any(suits[suit] == 3 for suit in private_suits):
            result["draws"].append("backdoor_flush")
        if rank[0] < 4:
            visible = private_ranks | public_ranks
            if 14 in visible:
                visible.add(1)
            private_only = private_ranks - public_ranks
            if 14 in private_only:
                private_only.add(1)
            completions = set()
            for start in range(1, 11):
                sequence = set(range(start, start+5))
                missing = sequence - visible
                if len(missing) == 1 and sequence & private_only:
                    value = next(iter(missing))
                    completions.add(RANKS[12 if value == 1 else value-2])
            if completions:
                result["draws"].append("straight_draw")
                result["straight_completion_ranks"] = sorted(completions, key=RANKS.index)
    return result


def analyze_reveal(hole, boards, actions, ordinal, bb):
    """Describe the hand as of each street; label amounts only when their semantics are known."""
    streets = {}
    folded = False
    for street in STREETS:
        board = boards[street]
        line = actions[street]
        amounts = Counter()
        balanced = True
        own = []
        for event in line:
            actor, kind = event["ordinal"], event["kind"]
            amount = event["amount"]
            if actor == ordinal and kind not in {"blind", "post", "refund"}:
                facing = max(amounts.values(), default=0) - amounts[ordinal] if balanced else None
                display = event["raw_amount"]
                known_size = event["amount_semantics"] in {"incremental", "raise_to"} and type(display) is int
                own.append({"seq": event["seq"], "action": kind, "amount": display,
                            "amount_semantics": event["amount_semantics"],
                            "amount_bb": round(display/bb, 3) if known_size and bb else None,
                            "facing_to_call": facing, "provenance": event["provenance"]})
            if kind in INVESTMENTS:
                if actor is None or type(amount) is not int or event["provenance"] == "unknown":
                    balanced = False
                else:
                    amounts[actor] += amount
        strength = street_strength(hole, board) if hole and board is not None else None
        status = ("already_folded" if folded else "acted" if own else
                  "no_action_recorded" if board is not None else
                  "board_unconfirmed" if line else "no_street_recorded")
        streets[street] = {"board": board, "strength": strength, "actions": own, "status": status}
        folded |= any(event["action"] == "fold" for event in own)
    return streets
