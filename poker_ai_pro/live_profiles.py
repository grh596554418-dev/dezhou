"""Load and apply reviewed player tendencies to live opponent ranges."""
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction

from .offline_review.ranges import BOARD_COUNT, LIKELIHOODS, strength


@dataclass(frozen=True)
class LiveProfile:
    label: str
    metrics: tuple
    reveals: tuple
    bb: int

    def __str__(self):
        return self.label


def texture(board):
    ranks = Counter(card[0] for card in board)
    suits = Counter(card[1] for card in board)
    return max(ranks.values(), default=0), max(suits.values(), default=0)


def size_band(amount, bb):
    if type(amount) is not int or amount <= 0:
        return None
    return 0 if amount <= 4*bb else 1 if amount <= 12*bb else 2 if amount <= 35*bb else 3


def reviewed_profile(label, group):
    reveals = []
    for reveal in group["revealed"]:
        if not reveal["cards"]:
            continue
        for street, item in reveal["street_analysis"].items():
            board = item["board"]
            if board is None:
                continue
            for event in item["actions"]:
                # Live route amounts are incremental. Do not compare uncertain legacy amounts.
                if event["action"] not in LIKELIHOODS:
                    continue
                raw = next(e for e in reveal["actions"][street] if e["seq"] == event["seq"])
                band = size_band(raw["amount"], group["bb"])
                if event["action"] != "check" and band is None:
                    continue
                previous = tuple((s, e["kind"]) for s, line in reveal["actions"].items()
                                 for e in line if e["seq"] < event["seq"]
                                 and e["ordinal"] == reveal["ordinal"] and e["kind"] in LIKELIHOODS)
                reveals.append((reveal["hand_id"], street, event["action"], reveal["position"],
                                texture(board), band, previous, strength(tuple(reveal["cards"]), tuple(board))))
    metrics = tuple((name, None, data["hits"], data["opportunities"])
                    for name, data in group["metrics"].items()) + tuple(
        (name, pos, entry["hits"], entry["opportunities"]) for name, data in group["metrics"].items()
        for pos, entry in data["by_position"].items() if pos != "unknown")
    return LiveProfile(label, metrics, tuple(reveals), group["bb"])


def action_context(action, prefix, seat, position):
    pre = [e for e in prefix if e.street == "preflop"]
    raises = [e for e in pre if e.kind == "raise"]
    if action.street == "preflop" and action.kind in {"call", "raise"} and len(raises) == 1 and raises[0].seat != seat:
        if any(e.seat == seat and e.kind == "call" for e in pre):
            return ("limper_fold_to_first_raise", "fold_to_first_raise")
        if position in {"BB"}:
            return ("bb_fold_to_first_raise", "fold_to_first_raise")
        return ("fold_to_first_raise",)
    if action.kind not in {"check", "bet"} or not raises or raises[-1].seat != seat:
        return ()
    if any(e.street == action.street and e.kind in {"bet", "raise", "call"} for e in prefix):
        return ()
    if action.street == "flop":
        return ("flop_cbet",)
    flop = [e for e in prefix if e.street == "flop" and e.kind in {"bet", "raise"}]
    if action.street == "turn" and len(flop) == 1 and flop[0].kind == "bet" and flop[0].seat == seat:
        return ("turn_barrel",)
    return ()


def live_adjustments(route, board, profiles, positions=None, *, reveal_trace=None, skip_tendencies=False):
    """Select comparable observations once per decision, and expose the evidence used."""
    positions = positions or {}
    adjustments = {}
    used = {}
    for index, action in enumerate(route):
        profile = profiles.get(action.seat)
        if not isinstance(profile, LiveProfile) or action.kind not in LIKELIHOODS:
            continue
        at_street = tuple(board[:BOARD_COUNT[action.street]])
        if len(at_street) != BOARD_COUNT[action.street]:
            continue
        prefix = route[:index]
        if any(event.kind == "unknown" for event in prefix):
            continue
        pos = positions.get(action.seat)
        factors = [Fraction(1)]*3
        for metric in (() if skip_tendencies else action_context(action, prefix, action.seat, pos)):
            choices = [(p, h, n) for name, p, h, n in profile.metrics
                       if name == metric and n >= 12 and (p is None or p == pos)]
            if choices:
                position, hits, count = max(choices, key=lambda sample: sample[0] is not None)
                rate = Fraction(hits+4, count+8)
                # A rare bet/continuation is modeled as more strength-selective.
                shift = Fraction(1, 2)-rate
                if action.kind == "check" or "fold_to" in metric:
                    shift = -shift
                factors[0] -= shift
                factors[2] += shift
                used[action.seat, metric + (f"@{position}" if position else "")] = (hits, count)
                break

        previous = tuple((e.street, e.kind) for e in prefix
                         if e.seat == action.seat and e.kind in LIKELIHOODS)
        # Require matched public texture, price band, position and own action prefix.
        band = size_band(action.amount, profile.bb)
        matches = {hand: tier for hand, street, kind, p, shape, price, earlier, tier in profile.reveals
                   if street == action.street and kind == action.kind and pos is not None and p == pos
                   and shape == texture(at_street) and price == band and earlier == previous}
        if len(matches) >= 5:
            if reveal_trace is not None:
                reveal_trace[f"{action.street}:{action.sequence}"] = sorted(matches)
            frequency = Counter(matches.values())
            baseline = sum(factors)/3
            for tier in range(3):
                factors[tier] = (24*factors[tier]+3*frequency[tier]*baseline)/(24+len(matches))
            used[action.seat, "reveal@" + action.street] = (len(matches), len(matches))
        if factors != [1, 1, 1]:
            adjustments[index] = tuple(factors)
    return adjustments, used


def estimate_live_ranges(hero, board, seats, route, priors, profiles, positions=()):
    from .offline_review.ranges import estimate_ranges

    factors, evidence = live_adjustments(route, board, dict(profiles), dict(positions))
    ranges, reports = estimate_ranges(hero, board, seats, route, priors, adjustments=factors)
    used = {(r["seat"], metric): value for r in reports for metric, value in r["history"].items()}
    used.update({key: value for key, value in evidence.items() if key[0] in seats})
    return ranges, used
