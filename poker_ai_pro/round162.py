"""Dynamic classic squid, tracked by confirmed participant ID across seat changes.

A Round is a post-event snapshot. Supply the whole lineup in one operation:
processing two departures one by one could incorrectly settle the round.
"""
from dataclasses import dataclass, replace
from fractions import Fraction

RULE_ID = "SQUID_DYNAMIC_6BB_V162"
PAYMENT_BB_PER_WINNER = 6
MAX_SEATS = 9


def player_id(value):
    if type(value) is not str or not value or value != value.strip() or not value.isprintable():
        raise ValueError("Expected a nonblank, exact participant ID")
    return value


def _players(values):
    if isinstance(values, (str, bytes, dict)):
        raise ValueError("Expected distinct participant IDs")
    try:
        ids = tuple(player_id(v) for v in values)
    except TypeError as exc:
        raise ValueError("Missing participants") from exc
    result = frozenset(ids)
    if len(result) != len(ids):
        raise ValueError("Duplicate participant")
    return result


@dataclass(frozen=True)
class Round:
    players: frozenset[str]
    holders: frozenset[str] = frozenset()
    away: frozenset[str] = frozenset()
    bb: int = 6

    def __post_init__(self):
        for attr in ("players", "holders", "away"):
            object.__setattr__(self, attr, _players(getattr(self, attr)))
        if type(self.bb) is not int or self.bb <= 0:
            raise ValueError("A positive big blind is required")
        if len(self.players) < 2 or len(self.seated) > MAX_SEATS:
            raise ValueError("Invalid number of participants or occupied seats")
        if not self.holders < self.players or not self.away <= self.players:
            raise ValueError("Impossible badge or departure list")
        # With one fish left, two participants still lack a fish. If exactly
        # one of them is away, that person pays and the other gets the last.
        # If both are away, keep the round open until someone returns.
        if self.remaining == 1 and len(self.away - self.holders) == 1:
            object.__setattr__(self, "holders", self.holders | self.seated)

    @property
    def seated(self):
        return self.players - self.away

    @property
    def total(self):
        return len(self.players) - 1

    @property
    def remaining(self):
        return self.total - len(self.holders)

    @property
    def complete(self):
        return self.remaining == 0

    @property
    def blocked(self):
        """Settlement suspended. Other eligible winners can still earn fish."""
        return len(self.away - self.holders) >= 2

    @property
    def loser(self):
        return next(iter(self.players - self.holders)) if self.complete else None

    @property
    def liability_bb(self):
        return self.total * PAYMENT_BB_PER_WINNER

    @property
    def payment_per_winner(self):
        return self.bb * PAYMENT_BB_PER_WINNER

    @property
    def transfers(self):
        """Chip transfers including departed participants."""
        if not self.complete:
            return None
        return {p: self.payment_per_winner if p in self.holders else -self.liability_bb * self.bb
                for p in sorted(self.players)}

    def lineup(self, seated_ids):
        """Apply confirmed returning players, departures and new entrants atomically.

        Pass only qualified players. A waiting newcomer is first included on
        the following hand. An existing participant sitting out is still in
        the round and is not necessarily away.
        """
        if self.complete:
            raise ValueError("Round already settled")
        seats = _players(seated_ids)
        return replace(self, players=self.players | seats, away=self.players - seats)

    def after_hand(self, winners):
        """Verified main-pot winners only. A split or repeat winner earns no fish."""
        winners = _players(winners)
        if self.complete or not winners or not winners <= self.seated:
            raise ValueError("Expected an open round and verified seated winners")
        if len(winners) != 1 or winners <= self.holders:
            return self
        return replace(self, holders=self.holders | winners)

    def expected_transfers(self, payer_weights=None):
        """Chip EV under explicit probabilities, never infer a forced loss on a stalled round."""
        if self.complete:
            if payer_weights is not None:
                raise ValueError("The loser is known")
            return {k: Fraction(v) for k, v in self.transfers.items()}
        if self.blocked:
            raise ValueError("Settlement suspended until a participant returns")
        if (not isinstance(payer_weights, dict) or set(payer_weights) != self.players - self.holders or
                any(type(w) not in (int, Fraction) or not 0 <= w <= 1 for w in payer_weights.values()) or
                sum(payer_weights.values()) != 1):
            raise ValueError("Expected exact payer probabilities over all nonholders")
        reward = Fraction(self.payment_per_winner)
        return {p: reward * (1 - len(self.players) * payer_weights.get(p, 0))
                for p in sorted(self.players)}

    def as_dict(self):
        return dict(rule=RULE_ID, players=sorted(self.players), holders=sorted(self.holders),
                    away=sorted(self.away), bb=self.bb)

    @classmethod
    def from_dict(cls, data):
        keys = ("players", "holders", "away")
        if (not isinstance(data, dict) or set(data) != {*keys, "rule", "bb"} or data["rule"] != RULE_ID or
                not all(type(data[k]) is list for k in keys)):
            raise ValueError("Invalid dynamic round snapshot")
        state = cls(data["players"], data["holders"], data["away"], data["bb"])
        if len(state.holders) != len(data["holders"]):
            raise ValueError("Unresolved automatic settlement in snapshot")
        return state
