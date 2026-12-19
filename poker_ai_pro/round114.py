"""Classic nine-player squid rounds with explicit settlement and bounded replay.

Each new hand uses the configured buy-ins (cash game with replenishment).
Only ownership and cumulative P/L carry across hands. An unfinished round has
no external payout, and is never counted as a completed evaluation unit.
"""
from dataclasses import dataclass

from .bots113 import play_hand, SEATS
from .g54.poker_math.squid_round import SquidRound


@dataclass(frozen=True)
class Step:
    hand: int
    button: int  # Initial dealer. table111.deal rotates by hand index.
    before: tuple
    after: tuple
    award: int | None
    result: object
    transfers: dict | None


@dataclass(frozen=True)
class Round:
    start_hand: int
    bb: int
    hands: int
    complete: bool
    holders: tuple
    awards: tuple
    chips: dict
    rake: int
    transfers: dict | None
    net: dict


def advance(state, result):
    """Only the unique main pot winner can acquire an unclaimed squid."""
    winners = tuple(result.main_winners)
    main = result.pots[0]
    if (len(set(winners))!=len(winners) or not set(winners)<=set(main.eligible)
            or main.winners and set(main.winners)!=set(winners)):
        raise ValueError("Contradictory main pot evidence")
    award = state.award_for_pot(set(winners))
    return state.after_hand(award),award


def iter_round(seed, styles="balanced", *, hand=0, button=1, bb=6, stacks=None,
               holders=(), max_hands=128):
    if type(max_hands) is not int or max_hands<1:
        raise ValueError("Expected a positive hand limit")
    owners = tuple(holders)
    if len(set(owners))!=len(owners):
        raise ValueError("Duplicate holder")
    state = SquidRound(frozenset(owners),bb)
    if state.complete:
        raise ValueError("Round already paid")
    for index in range(hand,hand+max_hands):
        before = tuple(sorted(state.holders))
        result = play_hand(seed,styles,hand=index,button=button,bb=bb,
                           stacks=stacks,holders=before)
        if set(result.net)!=set(SEATS) or sum(result.net.values())!=-result.rake:
            raise ArithmeticError("Unbalanced hand")
        state,award = advance(state,result)
        yield Step(index,button,before,tuple(sorted(state.holders)),award,result,state.transfers)
        if state.complete:
            break


def play_round(seed, styles="balanced", *, hand=0, button=1, bb=6, stacks=None,
               holders=(), max_hands=128):
    chips = dict.fromkeys(SEATS,0)
    awards = []
    rake = 0
    for step in iter_round(seed,styles,hand=hand,button=button,bb=bb,stacks=stacks,
                           holders=holders,max_hands=max_hands):
        rake += step.result.rake
        awards.append(step.award)
        for seat in SEATS:
            chips[seat] += step.result.net[seat]
    transfers = step.transfers
    net = {s:chips[s]+(transfers[s] if transfers else 0) for s in SEATS}
    if sum(net.values())!=-rake:
        raise ArithmeticError("Round does not reconcile")
    return Round(hand,bb,len(awards),transfers is not None,step.after,tuple(awards),
                 chips,rake,transfers,net)
