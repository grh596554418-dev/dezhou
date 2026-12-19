"""Select the frame values shared by the readout and offline decision."""

from dataclasses import dataclass

from ..observation import Field


CONFIDENCE = .78
STREETS = {0: "preflop", 3: "flop", 4: "turn", 5: "river"}


@dataclass(frozen=True, slots=True)
class Reading:
    raw: Field
    value: object = None
    status: str = "unknown"
    source: str = "frame"
    evidence: str | None = None


@dataclass(frozen=True, slots=True)
class DecisionInputs:
    frame: str
    fields: dict[str, Reading]
    identities: tuple

    def value(self, key):
        return self.fields[key].value


def select_inputs(observation, state, identities=()):
    def select(key):
        field = observation.fields.get(key, Field(reason="field_missing"))
        if "conflict" in field.reason or field.reason in {"duplicate_card", "duplicate_nickname_match"}:
            return Reading(field, status="conflict", evidence=observation.frame_id)
        status = ("unknown" if field.value is None else
                  "provisional" if field.confidence < CONFIDENCE else "known")
        return Reading(field, field.value, status, evidence=observation.frame_id)

    fields = {key: select(key) for key in (
        "table_id", "dealer", "hero.to_act", "hero.call_cost", "pot.total", "pot.collected", "squid.remaining",
        *(f"hero.{i}" for i in (1, 2)), *(f"board.{i}" for i in range(1, 6)),
        *(key for seat in range(1, 10) for key in (f"seat.{seat}.name", f"seat.{seat}.bet",
                                                 f"seat.{seat}.stack", f"squid.seat.{seat}")))}
    departed = {item.seat: item for item in state.absent_contributions} if state.evidence == observation.frame_id else {}
    recovered = {item.seat: item for item in state.wager_evidence
                 if item.street == state.street and item.basis == "reconciled_stack_and_pot"}
    candidates = {}
    for seat in range(1, 10):
        key = f"seat.{seat}.bet"
        item = fields[key]
        candidate = observation.fields.get(key+"_candidate")
        entry = recovered.get(seat)
        if (item.status == "unknown" and entry is not None and state.evidence == observation.frame_id
                and state.contributions is not None and state.contributions[seat-1] == entry.amount):
            fields[key] = Reading(item.raw, entry.amount, "known", entry.basis, entry.frame)
            continue
        if item.status != "unknown":
            continue
        if seat in departed and state.contributions is not None:
            entry = departed[seat]
            fields[key] = Reading(item.raw, entry.amount, "known", "hand_ledger", entry.frame)
        elif candidate and candidate.value is not None:
            # The screen reader exposes these digits separately after reconciliation failed.
            if (departed and state.contributions is not None
                    and state.contributions[seat-1] == candidate.value):
                fields[key] = Reading(item.raw, candidate.value, "provisional", "visible_digits",
                                      observation.frame_id)
            else:
                fields[key] = Reading(item.raw, status="conflict", evidence=observation.frame_id)
                if type(candidate.value) is int and candidate.value >= 0:
                    candidates[key] = candidate.value
        elif (departed and state.contributions is not None and state.contributions[seat-1] == 0
              and item.raw.reason in {"seat_not_displayed", "seat_amount_unreconciled"}):
            fields[key] = Reading(item.raw, 0, "known", "reconciled_ledger", observation.frame_id)
    proof = getattr(state,"collected237",())
    if (proof and state.status=="ok" and state.evidence==observation.frame_id
            and fields["pot.collected"].value==proof[2] and state.pot==fields["pot.total"].value):
        item = fields["pot.collected"]
        fields["pot.collected"] = Reading(item.raw, proof[1], "known", "collected237", proof[0])
        for i, amount in enumerate(state.contributions,1):
            key = f"seat.{i}.bet"
            if fields[key].raw.value is None:
                fields[key] = Reading(fields[key].raw, amount, "known", "collected237", proof[0])
    total, collected = fields["pot.total"].value, fields["pot.collected"].value
    if candidates and type(total) is int and type(collected) is int:
        placed = []
        for seat in range(1, 10):
            key = f"seat.{seat}.bet"
            amount = candidates.get(key, fields[key].value)
            occupied = observation.fields.get(f"seat.{seat}.occupied")
            if amount is None and fields[key].status == "unknown" and occupied and (
                occupied.value is False and occupied.confidence >= CONFIDENCE
            ):
                continue
            placed.append(amount)
        if all(type(amount) is int and amount >= 0 for amount in placed) and collected+sum(placed) == total:
            for key, amount in candidates.items():
                fields[key] = Reading(fields[key].raw, amount, "provisional", "visible_digits",
                                      observation.frame_id)
    return DecisionInputs(observation.frame_id, fields, identities)
