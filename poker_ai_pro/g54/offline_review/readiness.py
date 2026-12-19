"""Evidence checks and a replay-bound, integer contribution snapshot."""

from dataclasses import dataclass
from enum import StrEnum

from ..poker_math.settlement import layer_pots

CONFIDENCE = .78
from ..decision_timing import BUDGET_NS

FRESH_NS = BUDGET_NS
REQUIRED = (
    "table_id", "dealer", "hero.1", "hero.2", "pot.total",
    *(f"board.{seat}" for seat in range(1, 6)),
    *(f"seat.{seat}.bet" for seat in range(1, 10)),
)
DIAGNOSTIC = (
    "hero.to_act",
    *(f"seat.{seat}.occupied" for seat in range(1, 10)),
    *(f"seat.{seat}.stack" for seat in range(1, 10)),
)


class DecisionStage(StrEnum):
    OBSERVED = "OBSERVED"
    PARSED = "PARSED"
    RECONCILED = "RECONCILED"
    DECISION_READY = "DECISION_READY"
    ANALYZING = "ANALYZING"
    DELIVERED = "DELIVERED"
    REJECTED = "REJECTED"


@dataclass(frozen=True)
class Check:
    field: str
    value: object
    confidence: float | None
    source: str
    passed: bool
    reason: str


@dataclass(frozen=True)
class BoundLedger:
    source_sha256: str
    frame: int
    hand: str | None
    revision: int
    event_ids: tuple[str, ...]
    starting_stacks: tuple
    cumulative: tuple
    street_contributions: tuple
    remaining: tuple
    active: tuple
    pot: int
    projected_pools: tuple


def observed_checks(observation):
    source = f"{observation.source_id}/{observation.frame_id}/{observation.calibration_id}"
    checks = []
    for key in REQUIRED + DIAGNOSTIC:
        field = observation.fields.get(key)
        passed = field is not None and field.value is not None and field.confidence >= CONFIDENCE
        checks.append(Check(key, field.value if field else None, field.confidence if field else 0,
                            source, passed, field.reason if field else "missing"))
    return tuple(checks)


from poker_ai_pro.g54.poker_math.ledger import STREETS


def bind_ledger(data, state, ledger, stacks):
    """Verify an externally supplied ordered action prefix against a single frame."""
    event_ids = tuple(data.get("event_ids", (
        f"{data['source_sha256']}:{data['frame']}:{index}"
        for index in range(len(data["actions"]))
    )))
    if (len(event_ids) != len(data["actions"])
            or any(not isinstance(event, str) or not event.strip() for event in event_ids)
            or len(set(event_ids)) != len(event_ids)):
        raise ValueError("Action event IDs must be unique and cover the entire prefix")
    antes = ledger.balances("ante")
    wagers = ledger.balances("blind", "wager")
    refunds = ledger.balances("refund")
    street_amount = dict.fromkeys(range(1, 10), 0)
    for entry in ledger.entries:
        if entry.street == state.street:
            if entry.kind in {"blind", "wager"}:
                street_amount[entry.seat] += entry.amount
            elif entry.kind == "refund":
                street_amount[entry.seat] -= entry.amount
    net_wagers = {seat: wagers[seat] - refunds[seat] for seat in ledger.dealt}
    totals = {seat: antes[seat] + net_wagers[seat] for seat in ledger.dealt}
    remaining = {seat: stacks[seat] - totals[seat] for seat in ledger.dealt}
    pot = sum(totals.values())
    last_street = ledger.entries[-1].street
    if (pot != state.pot or tuple(street_amount.values()) != state.contributions
            or not 0 <= STREETS.index(state.street)-STREETS.index(last_street) <= 1):
        return None
    for seat, stack in remaining.items():
        observed = state.stacks[seat - 1] if state.stacks else None
        if observed is not None and observed != stack:
            return None
        occupied = state.seats[seat - 1] if state.seats else None
        if seat in ledger.active and occupied is False:
            return None
    return BoundLedger(
        data["source_sha256"], data["frame"], state.hand_id, state.revision,
        event_ids, tuple(sorted(stacks.items())), tuple(totals.items()),
        tuple(street_amount.values()), tuple(remaining.items()), ledger.active, pot,
        layer_pots(antes, net_wagers, ledger.active),
    )

