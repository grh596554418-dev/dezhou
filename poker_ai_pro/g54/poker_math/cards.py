"""Best five-card Hold'em ranking, with comparable category and tie breakers."""

from collections import Counter
from itertools import combinations

RANKS = "23456789TJQKA"
SUITS = "cdhs"
DECK = tuple(rank+suit for rank in RANKS for suit in SUITS)


def validate_cards(cards):
    cards = tuple(cards)
    if any(not isinstance(card, str) or card not in DECK for card in cards):
        raise ValueError("Cards must use a two-character rank and suit, e.g. As or Td.")
    if len(cards) != len(set(cards)):
        raise ValueError("Duplicate card.")
    return cards


def five_rank(cards):
    cards = validate_cards(cards)
    if len(cards) != 5:
        raise ValueError("Five distinct cards required.")
    return _five_rank(cards)


def _five_rank(cards):
    ranks = sorted((RANKS.index(card[0])+2 for card in cards), reverse=True)
    counts = Counter(ranks)
    by_count = sorted(((count, rank) for rank, count in counts.items()), reverse=True)
    flush = len({card[1] for card in cards}) == 1
    straight = 0
    if len(counts) == 5:
        if ranks[0]-ranks[-1] == 4:
            straight = ranks[0]
        elif ranks == [14, 5, 4, 3, 2]:
            straight = 5
    if straight and flush:
        return (8, straight)
    if by_count[0][0] == 4:
        return (7, by_count[0][1], by_count[1][1])
    if by_count[0][0] == 3 and by_count[1][0] == 2:
        return (6, by_count[0][1], by_count[1][1])
    if flush:
        return (5, *ranks)
    if straight:
        return (4, straight)
    if by_count[0][0] == 3:
        return (3, *(rank for _, rank in by_count))
    if by_count[0][0] == 2:
        return (2 if by_count[1][0] == 2 else 1, *(rank for _, rank in by_count))
    return (0, *ranks)


def reference_rank(cards):
    """Independent combinatorial oracle for tests and reference equity."""
    cards = validate_cards(cards)
    if not 5 <= len(cards) <= 7:
        raise ValueError("Ranking requires 5 to 7 cards.")
    return max(map(_five_rank, combinations(cards, 5)))


def reference_showdown(board, holes):
    board = validate_cards(board)
    if len(board) != 5 or any(len(cards) != 2 for cards in holes.values()):
        raise ValueError("A showdown requires five board cards and two cards per shown hand.")
    validate_cards((*board, *(card for cards in holes.values() for card in cards)))
    return {seat: reference_rank(board+tuple(cards)) for seat, cards in holes.items()}


def best_rank(cards):
    from .hand_masks import mask_rank
    return mask_rank(cards)


def showdown_ranks(board, holes):
    from .hand_masks import mask_showdown
    return mask_showdown(board, holes)
