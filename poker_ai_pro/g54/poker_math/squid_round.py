"""User-confirmed nine-seat squid round, with exact rational transfer accounting."""
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from math import isfinite

# Keep the original strategy-key ID; the exact node key also includes blinds.
RULE_ID = "SQUID_9_UNIQUE_8_CLOSE_36"
SEATS = frozenset(range(1, 10))
PAYMENT_BB_PER_WINNER = 6
WINNER_COUNT = len(SEATS) - 1


def observed_round(owners, remaining, dealt, big_blind):
    """Only complete, consistent evidence from a nine-seat round may supply an EV."""
    if (not dealt or len(dealt)!=9 or set(dealt) != SEATS or any(type(s) is not int for s in dealt)
            or not owners or len(owners) != len(SEATS)
            or any(x not in ("present","absent") for x in owners)
            or type(remaining) is not int):
        return None
    holders = frozenset(i for i, x in enumerate(owners, 1) if x == "present")
    if not 0 < remaining == WINNER_COUNT - len(holders):
        return None
    return SquidRound(holders, big_blind)


@lru_cache(maxsize=4096)
def _weighted_transfer(holders, winner, hero, weight, bb):
    state = SquidRound(holders, bb)
    if winner is not None:
        state = state.after_hand(state.award_for_pot({winner}))
    if state.complete:
        return float(state.transfers[hero])
    missing = SEATS - state.holders
    weights = {i: Fraction(str(weight)) if i == hero else Fraction(1) for i in missing}
    total = sum(weights.values())
    transfer = state.expected_transfers({i:w/total for i,w in weights.items()})[hero]
    # Legacy simulation exposes floats with the payment rounded before subtraction.
    return state.payment_per_winner - float(state.payment_per_winner - transfer)


def round_value(holders, active, ranks, hero, hero_weight=1., *, big_blind=6):
    """Hypothetical continuation. active is exactly the main pot's eligible set."""
    _seat(hero)
    if (not active or not set(active) <= SEATS or any(type(i) is not int or i not in ranks for i in active)
            or type(hero_weight) not in (float,int) or not isfinite(hero_weight) or hero_weight <= 0
            or type(big_blind) is not int or len(holders) >= WINNER_COUNT
            or any(type(i) is not int or i not in SEATS for i in holders)):
        raise ValueError("Invalid main pot or payment assumption")
    best = max(ranks[i] for i in active)
    winners = [i for i in active if ranks[i] == best]
    return _weighted_transfer(frozenset(holders), winners[0] if len(winners)==1 else None,
                              hero, hero_weight, big_blind)


def _seat(seat):
    if type(seat) is not int or seat not in SEATS:
        raise ValueError("Expected one of the nine squid seats.")
    return seat


@dataclass(frozen=True)
class SquidRound:
    holders: frozenset[int] = frozenset()
    big_blind: int = 6

    def __post_init__(self):
        if type(self.big_blind) is not int or self.big_blind <= 0:
            raise ValueError("Squid settlement requires a positive integer table big blind.")
        if type(self.holders) is not frozenset or len(self.holders) > WINNER_COUNT:
            raise ValueError("Expected at most eight unique squid holders.")
        for seat in self.holders:
            _seat(seat)

    @property
    def complete(self):
        return len(self.holders) == WINNER_COUNT

    @property
    def payment_per_winner(self):
        return PAYMENT_BB_PER_WINNER * self.big_blind

    @property
    def transfers(self):
        if not self.complete:
            return None
        payment = self.payment_per_winner
        return {seat: payment if seat in self.holders else -WINNER_COUNT * payment
                for seat in sorted(SEATS)}

    def award_for_pot(self, winners):
        """Main pot only. A split awards nobody, even with one non-holder."""
        if self.complete or not isinstance(winners, (set, frozenset)) or not winners:
            raise ValueError("An open round and a confirmed pot result are required.")
        for seat in winners:
            _seat(seat)
        if len(winners) != 1:
            return None
        winner = next(iter(winners))
        return None if winner in self.holders else winner

    def after_hand(self, award_seat):
        """Apply the reviewed award outcome of one hand; None means no award."""
        if self.complete:
            raise ValueError("Round already settled. Start a separate round if authorized.")
        if award_seat is None:
            return self
        seat = _seat(award_seat)
        if seat in self.holders:
            raise ValueError("A seat cannot acquire a second squid in the same round.")
        return SquidRound(self.holders | {seat}, self.big_blind)

    def next_round(self, *, enough_time):
        """Apply the platform's observed restart decision after settlement."""
        if not self.complete or type(enough_time) is not bool:
            raise ValueError("Restart requires a settled round and a confirmed time decision.")
        return SquidRound(big_blind=self.big_blind) if enough_time else None

    def expected_transfers(self, payer_weights=None):
        """All-seat EV in separate squid settlement units."""
        if self.complete:
            if payer_weights is not None:
                raise ValueError("A completed squid round has a deterministic payer.")
            return {seat: Fraction(amount) for seat, amount in self.transfers.items()}
        if not isinstance(payer_weights, dict) or set(payer_weights) != SEATS - self.holders:
            raise ValueError("Continuation must account for every eligible future payer.")
        for seat, weight in payer_weights.items():
            _seat(seat)
            if type(weight) not in (int, Fraction) or not 0 <= weight <= 1:
                raise ValueError("Payer probabilities must be nonnegative rational values.")
        if sum(payer_weights.values()) != 1:
            raise ValueError("Payer probabilities must sum to one.")
        payment = self.payment_per_winner
        return {seat: Fraction(payment) - len(SEATS)*payment*payer_weights.get(seat,0)
                for seat in sorted(SEATS)}

