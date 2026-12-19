"""Conservative state transitions on an ordered media timeline."""

from dataclasses import dataclass


STREETS = {0: "preflop", 3: "flop", 4: "turn", 5: "river"}


@dataclass(frozen=True, slots=True)
class TableState:
    revision: int
    status: str
    evidence: str | None = None
    table_id: str | None = None
    hand_id: str | None = None
    street: str | None = None
    dealer: int | None = None
    visible_cards: tuple | None = None
    hero_cards: tuple | None = None
    pot: int | None = None
    seats: tuple | None = None
    contributions: tuple | None = None
    stacks: tuple | None = None
    squid_remaining: int | None = None
    squid_owners: tuple | None = None
    actor: int | None = None
    hero_to_act: bool | None = None
    legal_actions: tuple | None = None
    valid_until_ns: int | None = None


@dataclass(frozen=True, slots=True)
class HandContext:
    table: tuple[str, str]
    dealer: int
    board: tuple
    hand_id: str
    hero: tuple | None


class StateTracker:
    def __init__(self, ttl_ns=2_000_000_000):
        if ttl_ns <= 0:
            raise ValueError("ttl_ns must be positive")
        self.ttl_ns = ttl_ns
        self.state = TableState(0, "empty")
        self.last_ns = None
        self.source = None
        self.context = None
        self.pending = None
        self.hand_number = 0

    def _clear(self, status, evidence=None, *, forget=True):
        self.state = TableState(self.state.revision+1, status, evidence)
        self.pending = None
        if forget:
            self.context = None
        return self.state

    def invalidate(self, status):
        return self._clear(status)

    def snapshot(self, now_ns):
        if self.state.valid_until_ns is not None and now_ns >= self.state.valid_until_ns:
            return self._clear("expired")
        if (self.last_ns is not None and now_ns-self.last_ns >= self.ttl_ns
                and (self.context is not None or self.pending is not None)):
            return self._clear("expired")
        return self.state

    def apply(self, observation, now_ns=None):
        captured = observation.capture_ns
        now = captured if now_ns is None else now_ns
        if self.source == observation.source_id and self.last_ns is not None and captured <= self.last_ns:
            return self.snapshot(now)
        if self.source != observation.source_id:
            self.context = self.pending = None
            self.source = observation.source_id
            self.last_ns = None
        had_gap = self.last_ns is not None and captured-self.last_ns >= self.ttl_ns
        self.last_ns = captured
        if now >= captured+self.ttl_ns:
            return self._clear("expired", observation.frame_id)
        if had_gap:
            self.context = self.pending = None
        if observation.status != "ok":
            return self._clear(observation.status, observation.frame_id)

        def value(key):
            field = observation.fields.get(key)
            return field.value if field is not None and field.confidence >= .78 else None

        table, dealer = value("table_id"), value("dealer")
        if table is None:
            return self._clear("table_unconfirmed", observation.frame_id)
        table_key = (table, observation.calibration_id)
        if self.context and self.context.table != table_key:
            self.context = self.pending = None
        if self.pending and self.pending[0] != table_key:
            self.pending = None
        board_slots = tuple(value(f"board.{index}") for index in range(1, 6))
        if dealer is None or any(card is None for card in board_slots):
            return self._clear("key_field_unconfirmed", observation.frame_id, forget=False)
        board = tuple(card for card in board_slots if isinstance(card, str))
        count = len(board)
        if count not in STREETS or board_slots != board+(False,)*(5-count):
            return self._clear("board_in_transition", observation.frame_id, forget=False)

        hero_slots = tuple(value(f"hero.{index}") for index in (1, 2))
        hero = hero_slots if all(isinstance(card, str) for card in hero_slots) else None
        previous = self.context
        same_seat = previous is not None and previous.dealer == dealer
        board_reset = same_seat and not board and bool(previous.board)
        hero_changed = same_seat and hero is not None and previous.hero is not None and hero != previous.hero
        new_hand = not same_seat or board_reset or hero_changed
        if not same_seat and previous is not None and board:
            return self._clear("dealer_change_with_board", observation.frame_id)
        if hero_changed and board:
            return self._clear("hero_change_with_board", observation.frame_id)
        if not new_hand and board[:len(previous.board)] != previous.board:
            return self._clear("board_conflict", observation.frame_id, forget=False)

        fingerprint = (table_key, dealer, board, hero)
        if new_hand or board != previous.board:
            if self.pending != fingerprint:
                cleared = self._clear("awaiting_confirmation", observation.frame_id, forget=False)
                self.pending = fingerprint
                return cleared
        self.pending = None
        if new_hand:
            self.hand_number += 1
        hand = f"{self.source}:{self.hand_number}" if new_hand else previous.hand_id
        self.context = HandContext(table_key, dealer, board, hand,
                                   hero or (previous.hero if not new_hand else None))
        pot = value("pot.total")
        bets = tuple(value(f"seat.{index}.bet") for index in range(1, 10))
        money_ok = pot is not None and all(bet is not None for bet in bets)
        seats = tuple(value(f"seat.{index}.occupied") for index in range(1, 10))
        self.state = TableState(
            revision=self.state.revision+1, status="ok" if money_ok else "amount_unconfirmed",
            evidence=observation.frame_id, table_id=table, hand_id=hand, street=STREETS[count],
            dealer=dealer, visible_cards=board, hero_cards=hero, pot=pot if money_ok else None,
            hero_to_act=value("hero.to_act"),
            seats=seats, contributions=bets if money_ok else None,
            stacks=tuple(value(f"seat.{index}.stack") for index in range(1, 10)),
            squid_remaining=value("squid.remaining"),
            squid_owners=tuple(value(f"squid.seat.{index}") for index in range(1, 10)),
            valid_until_ns=captured+self.ttl_ns,
        )
        return self.state
