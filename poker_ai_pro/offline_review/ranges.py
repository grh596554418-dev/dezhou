"""Causal, explicitly heuristic opponent ranges for offline review."""

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from itertools import combinations

from ..poker_math.cards import DECK, RANKS, best_rank
from ..poker_math.ledger import STREETS


@dataclass(frozen=True, slots=True)
class RouteAction:
    street: str
    seat: int | None
    kind: str
    amount: int | None = None
    pot_before: int | None = None
    evidence: str | None = None
    sequence: int | None = None


BOARD_COUNT = dict(zip(STREETS, (0, 3, 4, 5)))
# Relative likelihoods for weak, medium, and strong holdings. These are assumptions.
LIKELIHOODS = {
    "check": (5, 4, 3),
    "call": (2, 5, 4),
    "bet": (3, 4, 6),
    "raise": (1, 3, 8),
}


def ledger_route(entries, evidence=()):
    pot = 0
    amounts = {}
    route = []
    for entry in entries:
        kind = entry.kind
        key = entry.street, entry.seat
        before = amounts.get(key, 0)
        if kind == "wager":
            facing = max((v for (street, _), v in amounts.items() if street == entry.street), default=0)
            kind = "bet" if not facing else "raise" if before+entry.amount > facing else "call"
        if kind in LIKELIHOODS or kind == "fold":
            index = len(route)
            sequence, frame = evidence[index] if index < len(evidence) else (index+1, "bound ledger")
            route.append(RouteAction(entry.street, entry.seat, kind, entry.amount, pot, frame, sequence))
        if entry.kind in {"ante", "blind", "wager", "refund"}:
            delta = -entry.amount if entry.kind == "refund" else entry.amount
            pot += delta
            if entry.kind != "ante":
                amounts[key] = before+delta
    return tuple(route)


@lru_cache(maxsize=24000)
def strength(hand, board):
    ranks = tuple(sorted(RANKS.index(card[0])+2 for card in hand))
    if not board:
        low, high = ranks
        if low == high and high >= 9 or low >= 11:
            return 2
        return int(low == high or high == 14 or low >= 9 or hand[0][1] == hand[1][1] and high-low <= 2)
    ranking = best_rank(board+hand)
    if ranking[0] >= 2:
        # Do not class every hand as strong when the board itself already has that rank.
        return 2 if len(board) < 5 or ranking > best_rank(board) else 1
    top = max(RANKS.index(card[0])+2 for card in board)
    if ranking[0] == 1 and ranking[1] in ranks and ranking[1] >= top:
        return 2
    return int(ranking[0] == 1 or len(board) < 5 and any(
        sum(card[1] == suit for card in board+hand) == 4 and any(card[1] == suit for card in hand)
        for suit in {card[1] for card in hand}))


def likelihood(action, tier, prior):
    base = LIKELIHOODS[action.kind][tier]
    if action.kind != "check" and action.amount and action.pot_before:
        if action.amount*4 >= action.pot_before*3:
            base *= (1, 2, 3)[tier]
        elif action.amount*3 <= action.pot_before:
            base *= (3, 2, 2)[tier]
    if prior and action.street == "preflop" and action.kind in {"call", "bet", "raise"}:
        metric = "pfr" if action.kind in {"bet", "raise"} else "vpip"
        numerator, samples = prior[metric]
        if samples:
            rate = Fraction(numerator+1, samples+2)
            return base * (1+rate, Fraction(3, 2), 2-rate)[tier]
    return Fraction(base)


def normalize(weights):
    total = sum(weights.values())
    return {hand: weight/total for hand, weight in weights.items()}


def estimate_ranges(hero, board, seats, route, priors=None, support=None, *, adjustments=None):
    """Apply only the supplied decision prefix. Earlier steps see their own street board."""
    board = tuple(board)
    blocked = set(hero or ()) | set(board)
    all_hands = tuple(combinations((card for card in DECK if card not in blocked), 2))
    ranges, reports = {}, []
    priors = priors or {}
    adjustments = adjustments or {}
    for seat in seats:
        hands = all_hands if support is None else tuple(sorted(support.get(seat, ())))
        if not hands:
            continue
        weights = dict.fromkeys(hands, Fraction(1, len(hands)))
        before = weights
        steps = []
        known = [(index, action) for index, action in enumerate(route)
                 if action.seat == seat and action.kind in LIKELIHOODS]
        prior = priors.get(seat)
        used_metrics = set()
        for index, action in known:
            at_street = board[:BOARD_COUNT[action.street]]
            if len(at_street) != BOARD_COUNT[action.street]:
                continue
            factor = adjustments.get(index, (1, 1, 1))
            tiers = {hand: strength(hand, at_street) for hand in weights}
            multiplier = {hand: likelihood(action, tier, prior)*factor[tier] for hand, tier in tiers.items()}
            updated = normalize({hand: weight*multiplier[hand] for hand, weight in weights.items()})
            # Report the current strongest example and the largest individual probability shift.
            examples = sorted(weights, key=lambda hand: abs(updated[hand]-weights[hand]), reverse=True)[:2]
            steps.append({"action": action, "examples": [{"cards": hand, "multiplier": multiplier[hand],
                          "before": weights[hand], "after": updated[hand]} for hand in examples]})
            weights = updated
            if action.street == "preflop" and action.kind != "check":
                used_metrics.add("vpip" if action.kind == "call" else "pfr")
        ranges[seat] = weights
        reports.append({"seat": seat, "combos": len(weights), "steps": steps,
                        "prior": "uniform over legal combinations" if support is None else "uniform over modeled hypotheses",
                        "likelihood": "default strength and size heuristic",
                        "history": {metric: prior[metric] for metric in sorted(used_metrics)
                                    if prior and prior[metric][1]},
                        "top_weights": [{"cards": hand, "before": before[hand], "after": weights[hand]}
                                        for hand in sorted(weights, key=weights.get, reverse=True)[:5]]})
    return ranges, tuple(reports)
