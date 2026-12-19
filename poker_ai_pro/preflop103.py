"""Pair Monte Carlo trajectories across suit-isomorphic preflop deals."""
from .g54.poker_math.cards import RANKS, SUITS, validate_cards


def deck_for(hero):
    """Keep real cards, but deal equivalent cards at the same random indices.

    Preflop ranges here depend only on ranks and suitedness. Match the high
    card to slot h and a distinct low suit to slot s. For pairs either order
    works. Suits unused by Hero are interchangeable. These slots are arbitrary
    and never change a card label, a weight or a board after the flop.
    """
    high, low = sorted(validate_cards(hero), key=lambda c: (RANKS.index(c[0]), c[1]),
                       reverse=True)
    first, second = high[1], low[1]
    free = [s for s in SUITS if s not in (first, second)]
    if first == second:
        second = free.pop()
    order = (*free, first, second)
    return tuple(r+s for r in RANKS for s in order if r+s not in (high, low))
