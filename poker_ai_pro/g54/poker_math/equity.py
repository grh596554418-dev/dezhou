"""Blocker-aware exact and seeded equity for explicitly supplied holdings or ranges."""

from bisect import bisect
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from itertools import accumulate, combinations, product
from math import comb, log, prod, sqrt
from random import Random
from time import monotonic, perf_counter, thread_time

from .cards import DECK, reference_showdown, validate_cards
from .ledger import chips, seat_number
from .hand_masks import mask_showdown as showdown_ranks
from .joint_sampling import JointSampler, JointMassLimit


DECK_BITS = tuple((card, 1 << index) for index, card in enumerate(DECK))
CARD_BITS = dict(DECK_BITS)


@dataclass(frozen=True, slots=True)
class Combo:
    cards: tuple[str, str]
    weight: int = 1


@dataclass(frozen=True, slots=True)
class PoolEquity:
    eligible: tuple[int, ...]
    shares: dict[int, Fraction]
    intervals95: dict[int, tuple[float, float]] | None
    win_probabilities: dict[int, Fraction] | None = None
    tie_probabilities: dict[int, Fraction] | None = None


@dataclass(frozen=True, slots=True)
class EquityResult:
    method: str
    trials: int
    total_weight: int
    seed: int | None
    board: tuple[str, ...]
    dead: tuple[str, ...]
    ranges: dict[int, tuple[Combo, ...]]
    pools: tuple[PoolEquity, ...]


class EquityCancelled(RuntimeError):
    """The caller invalidated this computation."""


@dataclass
class EquityProfile:
    status: str = "NOT_EXECUTED"
    attempts: int = 0
    accepted: int = 0
    collisions: int = 0
    cumulative_builds: int = 0
    rank_evaluations: int = 0
    conditional_draws: int = 0
    joint_states: int = 0
    joint_transitions: int = 0
    joint_build_seconds: float = 0.0
    joint_draw_seconds: float = 0.0
    weight_seconds: float = 0.0
    rank_seconds: float = 0.0
    wall_seconds: float = 0.0
    cpu_seconds: float = 0.0


def equity(board, ranges, *, pools=None, dead=(), method="auto", exact_limit=10_000,
           samples=2000, seed=None, deadline=None, cancelled=None, profile=None, reference=False):
    """Return complete results only. reference=True restores legacy ranking and rejection."""
    started, cpu_started = perf_counter(), thread_time()
    if profile is not None:
        profile.__dict__.update(EquityProfile(status="RUNNING").__dict__)
    status = "FAILED"
    try:
        result = _equity(board, ranges, pools=pools, dead=dead, method=method,
                         exact_limit=exact_limit, samples=samples, seed=seed,
                         deadline=deadline, cancelled=cancelled, profile=profile, reference=reference)
        status = "COMPLETE"
        return result
    except TimeoutError:
        status = "TIMEOUT"
        raise
    except EquityCancelled:
        status = "CANCELLED"
        raise
    finally:
        if profile is not None:
            profile.status = status
            profile.wall_seconds = perf_counter() - started
            profile.cpu_seconds = thread_time() - cpu_started


def _equity(board, ranges, *, pools=None, dead=(), method="auto", exact_limit=10_000,
           samples=2000, seed=None, deadline=None, cancelled=None, profile=None, reference=False):
    """Use an absolute monotonic deadline. An interruption returns no partial equity."""
    def checkpoint():
        if cancelled is not None and cancelled():
            raise EquityCancelled("Equity task cancelled")
        if deadline is not None and monotonic() >= deadline:
            raise TimeoutError("Equity deadline elapsed")

    checkpoint()
    board = validate_cards(board)
    dead = validate_cards(dead)
    blocked = set(validate_cards(board+dead))
    if len(board) not in (0, 3, 4, 5) or not 1 <= len(ranges) <= 9:
        raise ValueError("Expected a legal board length and one to nine explicit seat ranges.")
    if method not in {"auto", "exact", "sample"}:
        raise ValueError("Unknown equity method.")
    chips(exact_limit, "exact_limit", 1)
    options = {}
    for seat in ranges:
        seat_number(seat)
    for seat, row in sorted(ranges.items()):
        checkpoint()
        seen = set()
        allowed = []
        for combo in row:
            cards = tuple(sorted(validate_cards(combo.cards)))
            chips(combo.weight, "range weight", 1)
            if len(cards) != 2 or cards in seen:
                raise ValueError("Each range must contain distinct two-card combos.")
            seen.add(cards)
            if not blocked.intersection(cards):
                allowed.append(Combo(cards, combo.weight))
        if not allowed:
            raise ValueError("The public/dead cards block an entire range.")
        options[seat] = tuple(allowed)
    groups = (tuple(options),) if pools is None else tuple(tuple(group) for group in pools)
    for group in groups:
        for seat in group:
            seat_number(seat)
    if not groups or any(not g or len(set(g)) != len(g) or not set(g) <= options.keys() for g in groups):
        raise ValueError("Each eligible group must contain distinct seats with explicit ranges.")
    missing = 5-len(board)
    available_count = len(DECK)-len(blocked)-2*len(options)
    if available_count < missing:
        raise ValueError("Too few unblocked cards for a complete deal.")
    bound = prod(len(row) for row in options.values())*comb(available_count, missing)
    if method == "auto":
        method = "exact" if bound <= exact_limit else "sample"
    if method == "exact" and bound > exact_limit:
        raise ValueError("Exact enumeration exceeds the declared upper bound.")
    if method == "sample":
        chips(samples, "samples", 1)
        if type(seed) is not int:
            raise ValueError("Sampling requires an explicit integer seed.")

    scores = [defaultdict(Fraction) for _ in groups]
    wins = [defaultdict(int) for _ in groups]
    ties = [defaultdict(int) for _ in groups]
    trials = total_weight = 0
    rank_showdown = reference_showdown if reference else showdown_ranks

    def record(assignment, runout, weight):
        nonlocal trials, total_weight
        holes = {seat: combo.cards for seat, combo in zip(options, assignment)}
        started = perf_counter() if profile is not None else 0
        ranks = rank_showdown(board+tuple(runout), holes)
        if profile is not None:
            profile.rank_seconds += perf_counter() - started
            profile.rank_evaluations += len(holes)
        for index, eligible in enumerate(groups):
            best = max(ranks[seat] for seat in eligible)
            winners = [seat for seat in eligible if ranks[seat] == best]
            outcomes = wins[index] if len(winners) == 1 else ties[index]
            for seat in winners:
                outcomes[seat] += weight
                scores[index][seat] += Fraction(weight, len(winners))
        trials += 1
        if profile is not None:
            profile.accepted = trials
        total_weight += weight

    def remaining(assignment):
        private = {card for combo in assignment for card in combo.cards}
        if len(private) != 2*len(assignment):
            return None
        return [card for card in DECK if card not in blocked and card not in private]

    rows = tuple(options.values())
    if method == "exact":
        for assignment in product(*rows):
            checkpoint()
            deck = remaining(assignment)
            if deck is not None:
                weight = prod(combo.weight for combo in assignment)
                for runout in combinations(deck, missing):
                    checkpoint()
                    record(assignment, runout, weight)
    else:
        rng = Random(seed)
        prepared = {}
        samplers = []
        for row in rows:
            if row not in prepared:
                cumulative = tuple(accumulate(item.weight for item in row))
                masks = tuple(CARD_BITS[first] | CARD_BITS[second]
                              for first, second in (item.cards for item in row))
                total = cumulative[-1]
                prepared[row] = row, cumulative, masks, total, len(row)-1
            samplers.append(prepared[row])
        if profile is not None:
            profile.cumulative_builds = len(prepared)
        blocked_bits = sum(CARD_BITS[card] for card in blocked)
        random = rng.random
        for _ in range(samples*50):
            checkpoint()
            if profile is not None:
                profile.attempts += 1
                started = perf_counter()
            # Consume exactly one draw per seat, including rejected assignments.
            # Retain reference seed streams for ordinary weights. Very large
            # integer weights cannot be represented by a 53-bit float draw.
            indices = tuple(bisect(cumulative, random()*total if total <= 2**53
                                   else rng.randrange(total), 0, high)
                            for _, cumulative, _, total, high in samplers)
            if profile is not None:
                profile.weight_seconds += perf_counter() - started
            used = blocked_bits
            for (_, _, masks, _, _), index in zip(samplers, indices):
                bits = masks[index]
                if used & bits:
                    if profile is not None:
                        profile.collisions += 1
                    break
                used |= bits
            else:
                deck = [card for card, bit in DECK_BITS if not used & bit]
                assignment = tuple(row[index] for (row, *_), index in zip(samplers, indices))
                record(assignment, rng.sample(deck, missing), 1)
                if trials == samples:
                    break
        if trials != samples and not reference:
            # Rejection decisions depend on validity, so the accepted draws already
            # have the same target law as the independent conditional top-up.
            started = perf_counter()
            try:
                conditional = JointSampler(
                    tuple(tuple((mask, combo.weight) for mask,combo in zip(masks, row))
                          for row, _, masks, _, _ in samplers), blocked_bits, checkpoint)
            except JointMassLimit:
                conditional = None
            if profile is not None:
                profile.joint_build_seconds = perf_counter()-started
            if conditional is not None and conditional.total:
                if profile is not None:
                    profile.joint_states = conditional.states
                    profile.joint_transitions = conditional.transitions
                try:
                    while trials < samples:
                        checkpoint()
                        started = perf_counter() if profile is not None else 0
                        indices, used = conditional.draw(rng, checkpoint)
                        deck = [card for card,bit in DECK_BITS if not used & bit]
                        runout = rng.sample(deck, missing)
                        if profile is not None:
                            profile.attempts += 1
                            profile.conditional_draws += 1
                            profile.joint_draw_seconds += perf_counter()-started
                        assignment = tuple(row[index] for row,index in zip(rows,indices))
                        record(assignment, runout, 1)
                finally:
                    conditional.close()
        if trials != samples:
            raise ValueError("Sampler could not obtain the requested number of blocker-compatible deals.")
    if not trials:
        raise ValueError("No blocker-compatible deals.")

    # Hoeffding bound with a union bound across all reported seat/pool shares.
    radius = sqrt(log(2*sum(map(len, groups))/.05)/(2*trials)) if method == "sample" else None
    pool_results = []
    for index, group in enumerate(groups):
        shares = {seat: scores[index][seat]/total_weight for seat in group}
        intervals = None if radius is None else {
            seat: (max(0.0, float(value)-radius), min(1.0, float(value)+radius))
            for seat, value in shares.items()
        }
        win_probabilities = {seat: Fraction(wins[index][seat], total_weight) for seat in group}
        tie_probabilities = {seat: Fraction(ties[index][seat], total_weight) for seat in group}
        pool_results.append(PoolEquity(group, shares, intervals, win_probabilities, tie_probabilities))
    checkpoint()
    return EquityResult(method, trials, total_weight, seed if method == "sample" else None,
                        board, dead, options, tuple(pool_results))

