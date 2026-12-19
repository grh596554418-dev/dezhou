"""Database-free preflop priors. Scores are ordinal heuristics, not equities.

The same likelihood applies to every unblocked combination within a class.
Normalize over available combinations, never over equally weighted classes.
"""
from bisect import bisect_left
from functools import lru_cache
from itertools import combinations
from math import exp, isfinite, log, log1p

from .g54.poker_math.cards import DECK, RANKS, validate_cards

DEPTHS = (20, 40, 60, 100, 150, 200, 300, 400)
_TIGHTNESS = {"UTG": .07, "UTG+1": .06, "UTG+2": .05, "LJ": .035,
              "HJ": .015, "CO": -.02, "BTN": -.06, "SB": -.035, "BB": -.07,
              "BTN / SB": -.085, "BTN/SB": -.085, "MP": .035}


@lru_cache(maxsize=2652)
def _class(cards):
    hi, lo = sorted(validate_cards(cards), key=lambda c: RANKS.index(c[0]), reverse=True)
    suffix = "" if hi[0] == lo[0] else ("s" if hi[1] == lo[1] else "o")
    return hi[0] + lo[0] + suffix


def hand_class(cards):
    return _class(tuple(cards))


COMBOS = tuple(combinations(DECK, 2))
CLASSES = tuple(sorted({hand_class(cards) for cards in COMBOS}))


def _score(name, bb):
    # Log depth gives diminishing returns to implied-odds hands.
    deep = log(bb / 20) / log(20)
    hi, lo = map(RANKS.index, name[:2])
    if hi == lo:
        return .51 + .04 * hi + .055 * deep * max(0, 1 - hi / 8)
    suited = name.endswith("s")
    gap = min(hi - lo, lo + 1 if hi == 12 else 13)
    connected = max(0, 4 - gap) / 3
    raw = (.08 + .036 * hi + .022 * lo + .036 * (lo >= 8)
           + .025 * (hi == 12) + .012 * connected + .04 * suited)
    return raw + deep * (.035 * suited + .035 * connected - .025 * (not suited))


_GRID = {name: tuple(_score(name, bb) for bb in DEPTHS) for name in CLASSES}


def strength(cards, depth_bb):
    """Linear interpolation in BB. Extrapolation uses nearest boundary values."""
    if not isfinite(depth_bb) or depth_bb <= 0:
        raise ValueError("Expected positive finite depth")
    curve = _GRID[hand_class(cards)]
    idx = bisect_left(DEPTHS, depth_bb)
    if idx == 0 or idx == len(DEPTHS):
        return curve[0 if not idx else -1]
    fraction = (depth_bb - DEPTHS[idx-1]) / (DEPTHS[idx] - DEPTHS[idx-1])
    return curve[idx-1] + fraction * (curve[idx] - curve[idx-1])


def weight(cards, depth_bb, position, history):
    """Likelihood of one seat's prior voluntary actions at absolute targets in BB.

    No action implies a uniform deal. Forced posts are not voluntary evidence.
    Smooth thresholds approximate continuation and aggression separately.
    """
    score = strength(cards, depth_bb)
    offset = _TIGHTNESS.get(position, 0.)
    result = 1.
    for action, target in history:
        if action in ("ante", "blind", "sb", "bb"):
            continue
        if target is None and action in ("check", "fold"):
            target = 0
        if not isfinite(target) or target < 0:
            raise ValueError("Invalid action target")
        level = .40 + offset + .079 * log1p(min(target, depth_bb, DEPTHS[-1]))
        if action in ("3bet", "4bet", "reraise", "re-raise"):
            level += .035
        cont = 1 / (1 + exp((level - score) / .08))
        attack = 1 / (1 + exp((level + .17 - score) / .07))
        if action in ("raise", "bet", "open", "reraise", "re-raise",
                      "3bet", "4bet", "allin", "all-in", "all_in", "jam", "shove"):
            likelihood = cont * attack
        elif action in ("call", "limp"):
            likelihood = cont * (1 - attack)
        elif action == "check":
            likelihood = 1 - attack
        elif action == "fold":
            likelihood = 1 - cont
        else:
            raise ValueError(f"Unsupported preflop action {action!r}")
        result *= max(1e-12, likelihood)
    return max(result, 1e-300)
