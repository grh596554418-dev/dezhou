"""Recheck a covered hero badge after binding all nine dealt seats.

The tracker precedes the action ledger, so it cannot always establish the
number dealt. Never replace the original state, counters or raw observations.
Only a same-frame complete set of other badges may resolve this one gap.
"""
from dataclasses import asdict
from hashlib import sha256
import json
import re

from .hero60 import COVERED
from .observation import Field, Observation
from .squid86 import SquidEvidence, SEATS

KEYS = ("surface", "table_id", "identity.room_change", "identity.table_id", "dealer",
        "hero.to_act", "hero.1", "hero.2", "pot.total", "pot.collected", "squid.remaining",
        "hand.settlement_banner", "hand.squid_settlement_animation", "hand.external_transfers",
        *(f"board.{n}" for n in range(1,6)),
        *(f"squid.seat.{s}" for s in SEATS),
        *(f"seat.{s}.{key}" for s in SEATS for key in ("bet", "occupied", "not_dealt")))
ERRORS = (KeyError, ValueError, TypeError, AttributeError, IndexError, ArithmeticError)


def _digest(data):
    return sha256(json.dumps(data, sort_keys=True, separators=(",",":"), allow_nan=False).encode()).hexdigest()


def _binding(state, replay):
    # Includes frame source, exact position, ledger actions and unmodified badges.
    sk = ("status", "evidence", "revision", "table_id", "hand_id", "street", "dealer",
          "hero_cards", "visible_cards", "stacks", "seats", "contributions", "pot", "actor",
          "hero_to_act", "squid_remaining", "squid_owners", "valid_until_ns")
    rk = ("source_sha256", "source_basis", "timestamp", "table_id", "hand_id", "state_version",
          "frame", "hero_seat", "game", "blinds", "ante", "small_blind", "big_blind", "position",
          "stacks", "actions", "panel_route", "event_ids", "legal_rule_profile", "observed_squid",
          "squid_counter_evidence", "squid_evidence86")
    return _digest([[getattr(state,k) for k in sk], [replay.get(k) for k in rk]])


def _read(state, replay, obs, dealt):
    seats = tuple(dealt)
    owners = list(state.squid_owners)
    order = replay["legal_rule_profile"]["clockwise_dealt_seats"]
    counter = state.squid_remaining
    if (replay["game"] != "classic-squid" or replay["data_class"] != "VERIFIED"
            or replay.get("binding_error") or replay["rules_status"] != "VERIFIED"
            or type(replay["hero_seat"]) is not int or replay["hero_seat"] != 1
            or type(state.actor) is not int or state.actor != 1 or state.hero_to_act is not True
            or type(state.dealer) is not int or state.dealer not in SEATS
            or not all(type(s) is int for s in order)
            or list(order)!=[(state.dealer-1-i)%9+1 for i in range(9)]
            or type(replay["frame"]) is not int or replay["frame"]<0
            or not re.fullmatch("[0-9a-f]{64}",replay["source_sha256"])
            or replay["source_basis"] not in ("capture_frame_sha256","original_video_sha256")
            or state.status != "ok" or obs.status != "ok" or not obs.calibration_id
            or not obs.source_id or not state.hand_id.startswith(obs.source_id+":")
            or state.evidence != obs.frame_id or state.hand_id != replay["hand_id"]
            or state.table_id != replay["table_id"] or state.revision != replay["state_version"]
            or type(obs.capture_ns) is not int or obs.capture_ns < 0
            or not re.fullmatch(re.escape(obs.source_id)+":[0-9]+",obs.frame_id)
            or len(seats)!=9 or not all(type(n) is int for n in seats) or sorted(seats)!=list(SEATS)
            or replay["blinds"] not in ([2,4],[3,6]) or replay["ante"] != replay["blinds"][0]
            or len(state.seats)!=9 or not all(v is True for v in state.seats)
            or set(replay["stacks"]) != set(map(str,SEATS)) or len(owners)!=9 or owners[0] is not None
            or any(v not in ("present","absent") for v in owners[1:])
            or type(counter) is not int or not 1 <= counter <= 8
            or list(replay["observed_squid"]["ownership"]) != owners
            or replay["observed_squid"]["remaining"] != counter):
        return None
    fields = obs.fields

    def value(key):
        f = fields[key]
        if (type(f.confidence) not in (int,float) or not .78 <= f.confidence <= 1
                or "conflict" in f.reason):
            raise ValueError("Insufficient direct evidence")
        return f.value

    raw = fields["squid.seat.1"]
    if (raw.value is not None or raw.reason != COVERED or raw.confidence != 0
            or value("squid.remaining")!=counter or value("surface")!="table"
            or value("dealer")!=state.dealer or value("hero.to_act") is not True
            or value("hand.settlement_banner") is not False
            or any(fields.get(key) and fields[key].value for key in (
                "identity.room_change","hand.squid_settlement_animation",
                "hand.external_transfers"))
            or [value("hero.1"),value("hero.2")] != list(state.hero_cards)
            or [value(f"board.{i}") for i in range(1,6)] != list(state.visible_cards)+[False]*(5-len(state.visible_cards))
            or value("pot.total")!=state.pot or value("pot.collected")+sum(state.contributions)!=state.pot
            or [value(f"seat.{s}.bet") for s in SEATS] != list(state.contributions)
            or [value(f"squid.seat.{s}") for s in SEATS[1:]] != owners[1:]):
        return None
    rooms = {value(k) for k in ("identity.table_id","table_id")
             if k in fields and fields[k].value is not None}
    if len(rooms)>1 or rooms and not state.table_id.startswith("capture:") and state.table_id not in rooms:
        return None
    prior = replay.get("squid_evidence86")
    if prior is not None:
        if (prior["reason"] != "nine_dealt_unconfirmed" or prior["recoveries"]
                or prior["frame"]!=obs.frame_id or prior["hand"]!=state.hand_id
                or prior["remaining"]!=counter or list(prior["owners"])!=owners
                or _digest(prior["counter"])!=_digest(asdict(fields["squid.remaining"]))):
            return None
    live = replay.get("squid_counter_evidence")
    if live is not None:
        if (not prior or live["frame"]!=replay["frame"] or live["calibration"]!=obs.calibration_id
                or live.get("capture_frame_id",f"{obs.source_id}:{replay['frame']}")!=obs.frame_id
                or live.get("capture_ns",obs.capture_ns)!=obs.capture_ns
                or live["accepted"]!=counter or _digest(live["hero_badge"])!=_digest(asdict(raw))
                or _digest(live["raw"])!=_digest(asdict(fields["squid.remaining"]))
                or not 0 < state.valid_until_ns-obs.capture_ns <= 2_000_000_000):
            return None
    elif state.evidence != f"{obs.source_id}:{replay['frame']}":
        # Legacy replay leases used a virtual clock. Bind by original frame ID.
        return None
    proof = SquidEvidence().update(obs,state.table_id,state.hand_id,dealt=seats,ante=replay["ante"])
    if proof["reason"]!="one_obscured_conservation" or proof["covered"]!=(1,):
        return None
    return dict(seat=1, frame=replay["frame"], evidence=state.evidence, source=proof["reason"],
                counter=counter, raw_owners=owners, owners=list(proof["owners"]), value=proof["owners"][0])


def capture(state, replay, observation, dealt):
    """Return a replay copy. A failed recheck removes any previous proof."""
    result = dict(replay)
    result.pop("squid_proof101",None)
    try:
        summary = _read(state,result,observation,dealt)
        if not summary:
            return result
        from .g54.p1_engine import bind_input
        from .g54.p1_rules import derive_limits
        bound = bind_input(state,result)
        if sorted(bound.ledger.dealt)!=list(SEATS):
            return result
        derive_limits(bound,continuation=True)
        proof = dict(summary, binding=_binding(state,result), capture_ns=observation.capture_ns,
                     source_id=observation.source_id, calibration=observation.calibration_id,
                     fields={k:asdict(observation.fields[k]) for k in KEYS if k in observation.fields})
        result["squid_proof101"] = dict(proof,digest=_digest(proof))
    except ERRORS:
        pass
    return result


def validate(state, replay, dealt):
    """Rebuild the inference from the bound raw reads. The caller binds the ledger."""
    try:
        proof = dict(replay["squid_proof101"])
        digest = proof.pop("digest")
        if digest != _digest(proof) or proof["binding"] != _binding(state,replay):
            return None
        fields = {k:Field(**v) for k,v in proof["fields"].items()}
        obs = Observation(proof["evidence"],proof["source_id"],proof["capture_ns"],proof["calibration"],fields)
        summary = _read(state,replay,obs,dealt)
        if summary and all(proof[k]==v for k,v in summary.items()):
            return dict(summary,digest=digest)
    except ERRORS:
        pass
    return None
