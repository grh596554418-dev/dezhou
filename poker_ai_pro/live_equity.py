"""Live conditional call values from an observed table ledger."""

from dataclasses import dataclass
from functools import lru_cache
import re

from .poker_math.equity import Combo, equity
from .poker_math.settlement import layer_pots
from .poker_math.ledger import drop_refund
from .offline_review.ranges import RouteAction


STREETS = ("preflop", "flop", "turn", "river")


@dataclass(frozen=True)
class CallLedger:
    ante: int
    wagers: tuple
    current: tuple
    stacks: tuple
    active: tuple
    street: str


def observed_ledger(tracker, state, active):
    if not state.street or state.contributions is None or state.pot is None or state.stacks is None:
        return None
    streets = STREETS[:STREETS.index(state.street)+1]
    ante = tracker.collected.get("preflop")
    if type(ante) is not int or ante < 0:
        return None
    totals = [0]*9
    for street in streets:
        if street not in tracker.balanced or tracker.collected.get(street) != ante+sum(totals):
            return None
        bets, _ = tracker.balanced[street]
        totals = [total+bet for total, bet in zip(totals, bets)]
    if ante+sum(totals) != state.pot:
        return None
    return CallLedger(ante, tuple(totals), state.contributions, state.stacks,
                      tuple(sorted(seat+1 for seat in active)), state.street)


def call_scenarios(ledger, cost):
    """Bracket outstanding calls without assuming new raises or later-street bets."""
    if 1 not in ledger.active or any(type(ledger.stacks[seat-1]) is not int for seat in ledger.active):
        return ()
    if type(cost) is not int or not 0 < cost <= ledger.stacks[0]:
        return ()
    high = max(ledger.current)
    if cost != min(ledger.stacks[0], high-ledger.current[0]):
        return ()
    wagers = {seat: total for seat, total in enumerate(ledger.wagers, 1)}
    wagers[1] += cost
    outstanding = {seat: min(high-ledger.current[seat-1], ledger.stacks[seat-1])
                   for seat in ledger.active if seat != 1 and high > ledger.current[seat-1]
                   and ledger.stacks[seat-1] > 0}
    outcomes = []
    for all_call in ((False, True) if outstanding else (False,)):
        projected = {seat: amount+(outstanding.get(seat, 0) if all_call else 0)
                     for seat, amount in wagers.items()}
        active = ledger.active if all_call else tuple(seat for seat in ledger.active if seat not in outstanding)
        try:
            drop_refund(projected, active)
        except ValueError:
            return ()
        pots = layer_pots({1: ledger.ante}, projected, active)
        if any(not pot.eligible and len(pot.contributors) > 1 for pot in pots):
            return ()
        valid = tuple(pot for pot in pots if pot.ante or len(pot.contributors) > 1)
        if not any(pot.gross and 1 in pot.eligible for pot in valid):
            return ()
        outcomes.append((all_call, valid))
    return tuple(outcomes)


def priors_from_profiles(profiles):
    result = {}
    for seat, profile in profiles:
        prior = {}
        for metric in ("VPIP", "PFR"):
            match = re.search(rf"{metric} (\d+)/(\d+)", str(profile))
            prior[metric.lower()] = tuple(map(int, match.groups())) if match else (0, 0)
        result[seat+1] = prior
    return result


@lru_cache(maxsize=96)
def estimate_call(hero, board, ledger, cost, route, profiles, attacker, positions=()):
    scenarios = call_scenarios(ledger, cost)
    if not scenarios:
        return (), ()
    opponents = tuple(seat for seat in ledger.active if seat != 1)
    earlier = tuple(route)
    if attacker is not None and not any(action.seat == attacker+1 and action.street == ledger.street
                                       and action.kind in {"raise", "bet"} for action in earlier):
        highest = max(ledger.current)
        earlier += (RouteAction(ledger.street, attacker+1, "bet", highest,
                                ledger.ante+sum(ledger.wagers)-sum(ledger.current)),)
    from .live_profiles import estimate_live_ranges

    structured = tuple((seat+1, profile) for seat, profile in profiles)
    ranges, history = estimate_live_ranges(hero, board, opponents, earlier, priors_from_profiles(profiles),
                                           structured, positions)
    results = []
    for all_call, pots in scenarios:
        eligible = [pot for pot in pots if 1 in pot.eligible]
        seats = {seat for pot in pots for seat in pot.eligible}
        combos = {seat: tuple(Combo(cards, max(1, round(weight*1_000_000)))
                             for cards, weight in ranges[seat].items())
                  for seat in seats if seat != 1}
        combos[1] = (Combo(hero),)
        sample = equity(board, combos, pools=tuple(pot.eligible for pot in eligible),
                        samples=500, seed=73)
        pot_total = sum(pot.gross for pot in eligible)
        expected = low = high = 0.0
        shares = {}
        for pot, pool in zip(eligible, sample.pools):
            share = float(pool.shares[1])
            shares[id(pot)] = share
            lower, upper = pool.intervals95[1] if pool.intervals95 else (share, share)
            expected += pot.gross*share
            low += pot.gross*lower
            high += pot.gross*upper
        results.append((all_call, pots, pot_total, expected, low, high,
                        tuple(shares.get(id(pot)) for pot in pots)))
    used = tuple((seat, metric, hits, count) for (seat, metric), (hits, count) in history.items())
    return tuple(results), used
