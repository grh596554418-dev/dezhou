"""Exact best-hand ranking from rank and suit masks."""
from .cards import DECK, validate_cards


def _descending(mask):
    return tuple(index+2 for index in range(12,-1,-1) if mask & (1 << index))


def _straight(mask):
    for top in range(12,3,-1):
        if (mask >> (top-4)) & 31 == 31:
            return top+2
    return 5 if mask & 0x100F == 0x100F else 0


RANK_VALUES = tuple(_descending(mask) for mask in range(8192))
STRAIGHT_HIGH = tuple(_straight(mask) for mask in range(8192))
CARD_PARTS = {card:(1 << (index//4),index % 4) for index,card in enumerate(DECK)}


def _rank(bits, paired, trips, quads, suits):
    flush = next((mask for mask in suits if mask.bit_count() >= 5), 0)
    if flush and STRAIGHT_HIGH[flush]:
        return (8, STRAIGHT_HIGH[flush])
    if quads:
        return (7, quads.bit_length()+1, (bits ^ quads).bit_length()+1)
    if trips:
        top_trip = 1 << (trips.bit_length()-1)
        other_pair = paired ^ top_trip
        if other_pair:
            return (6, top_trip.bit_length()+1, other_pair.bit_length()+1)
    if flush:
        return (5, *RANK_VALUES[flush][:5])
    if STRAIGHT_HIGH[bits]:
        return (4, STRAIGHT_HIGH[bits])
    if trips:
        return (3, trips.bit_length()+1, *RANK_VALUES[bits ^ trips][:2])
    if paired:
        if paired.bit_count() >= 2:
            high, low = RANK_VALUES[paired][:2]
            kicker = bits ^ ((1 << (high-2)) | (1 << (low-2)))
            return (2, high, low, kicker.bit_length()+1)
        return (1, paired.bit_length()+1, *RANK_VALUES[bits ^ paired][:3])
    return (0, *RANK_VALUES[bits][:5])


def _parts(cards, bits=0, paired=0, trips=0, quads=0, suits=(0,0,0,0)):
    suits = list(suits)
    for card in cards:
        bit, suit = CARD_PARTS[card]
        quads |= trips & bit
        trips |= paired & bit
        paired |= bits & bit
        bits |= bit
        suits[suit] |= bit
    return bits, paired, trips, quads, suits


def mask_rank(cards):
    cards = validate_cards(cards)
    if not 5 <= len(cards) <= 7:
        raise ValueError("Ranking requires 5 to 7 cards.")
    return _rank(*_parts(cards))


def mask_showdown(board, holes):
    board = validate_cards(board)
    if len(board) != 5 or any(len(cards) != 2 for cards in holes.values()):
        raise ValueError("A showdown requires five board cards and two cards per shown hand.")
    validate_cards((*board, *(card for cards in holes.values() for card in cards)))
    common = _parts(board)
    return {seat:_rank(*_parts(cards,*common)) for seat,cards in holes.items()}
