"""Current-street opponent response for conditional training. Not a solved policy."""
from functools import lru_cache
from math import exp
from itertools import combinations

from .response55 import probabilities
from .g54.poker_math.hand_masks import mask_rank
from .g54.poker_math.cards import RANKS, DECK


@lru_cache(maxsize=16384)
def private_trips(board, hand):
    rank = mask_rank(board + hand)
    return rank[0] == 3 and any(c[0] == RANKS[rank[1]-2] for c in hand)


@lru_cache(maxsize=32)
def _river_order(board):
    # Cache by public board only. The respondent never sees other hole cards.
    available = [c for c in DECK if c not in board]
    return sorted(((mask_rank(board + (a,b)), a, b)
                   for a,b in combinations(available,2)), reverse=True)


@lru_cache(maxsize=16384)
def river_edge(board, hand):
    """Sign of showdown margin versus the best unblocked two-card hand."""
    if len(board)!=5 or len(hand)!=2:
        raise ValueError("Expected five board and two private cards")
    mine = mask_rank(board + hand)
    best = next(rank for rank,a,b in _river_order(board)
                if a not in hand and b not in hand)
    return (mine > best) - (mine < best)


def protected_call(board, hand, active, cost, total, bb):
    """A closing call cannot lose chips under the modeled capped rake.

    total is already limited to layers contestable after calling. At most
    active-1 merged layers can split (eligibility strictly decreases). Each
    such layer may round down, hence subtract up to active-2 additional chips.
    Reserve the entire rake cap even when a higher side pot is inaccessible.
    """
    edge = river_edge(tuple(board),tuple(hand))
    if edge < 0:
        return False
    net = total + cost - 3*bb
    lower = net if edge > 0 else net//active - (active-2)
    return lower >= cost


@lru_cache(4096)
def _paired(board):
    return len({card[0] for card in board}) < len(board)


def prior(board, hand, *, position, due, call, minimum, active, callers, raises,
          facing, total, stack, last, bb, defer_river_guard=False, terminal172=False):
    """Aggregate v55 actions before profile mixing. Keep the legal raise target."""
    board, hand = tuple(board), tuple(hand)
    dist = probabilities(board, hand, position, due, call, minimum, active, callers,
                         raises, facing, total, stack, last, bb, terminal172=terminal172)
    fold = dist.get(('FOLD', 0), 0.)
    target, raise_mass = minimum, 0.
    if minimum is not None:
        for (a,t),p in dist.items():
            if a in ('RAISE','ALL_IN','BET'):
                target, raise_mass = t,p
                break
    # Calling closes the action even if raising is also legal. Conserve
    # the original raise frequency and target. The engine checks again
    # after history mixing with the exact pot layers and clockwise order.
    # Changing rollout boards defer this to the equivalent fast showdown
    # check on a sampled fold, avoiding a full sort for every board.
    if (not defer_river_guard and len(board)==5 and due>0 and last
            and protected_call(board,hand,active,min(due,stack),total,bb)):
        return (0.,1.-raise_mass,raise_mass), target
    # v55 subtracts .10 from all trips on a paired board. Restore the same
    # trips score as on an unpaired board if the private cards make trips.
    # Undo the score penalty in log odds, using the v55 logistic scale.
    if _paired(board) and private_trips(board, hand):
        fold = fold / (fold + (1.-fold)*exp(.10/.082))
    # A free card is the limiting case as incremental flop/turn cost tends
    # to zero. Smooth the fold mass over one v55 price transition width.
    # Leave the river alone: no further card can improve a bluff catcher.
    if len(board) < 5:
        cost = min(due, stack)
        price = cost/(total+cost)
        fold *= min(1., .65*price/.082)
    return (fold, max(0.,1.-fold-raise_mass), raise_mass), target
