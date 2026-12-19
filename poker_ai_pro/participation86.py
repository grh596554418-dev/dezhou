"""Distinguish the eight-seat betting ledger from a verified nine-player round."""
from hashlib import sha256
import json

from .g54.poker_math.squid_round import SEATS, observed_round

STREETS = ("preflop", "flop", "turn", "river")


def _digest(data):
    return sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _binding(replay):
    return {key: replay[key] for key in ("table_id", "hand_id", "state_version",
        "frame", "source_sha256", "hero_seat", "blinds")}


def recovery_detail(proof):
    status = "持鱼" if proof["value"] == "present" else "未持鱼"
    held = proof["raw_owners"].count("present")
    return (f"鱼标补证 · 1号{status} · 本方标志被控件遮挡，九人账本已核实。"
            f"同帧另八席已持 {held} 条，剩余 {proof['counter']} 条，按总数 8 条推导。"
            f"证据帧 {proof['frame']}")


def capture(previous, state, replay, observation, lineup, dealt, *, panel_tracker=None):
    """Attach direct evidence only. No recovered badge may establish participation."""
    from .squid86 import BADGES, COUNTERS

    replay.pop("round_evidence86", None)
    replay.pop("panel_seat216", None)
    if (len(dealt) != 8 or not set(dealt) < SEATS or observation is None
            or observation.status != "ok" or state.evidence != observation.frame_id
            or replay.get("binding_error") or set(map(str, dealt)) != set(replay.get("stacks", {}))):
        return None
    seat, = SEATS - set(dealt)
    row = lineup.get(seat)
    fields = observation.fields

    def value(key, reasons=None):
        field = fields.get(key)
        if (field and .78 <= field.confidence <= 1 and
                (reasons is None or field.reason in reasons)):
            return field.value

    owners = tuple(state.squid_owners or ())
    left = state.squid_remaining
    prefix = f"seat.{seat}."
    panel = getattr(panel_tracker, "panel_names", False) is True
    if panel:
        stamp = panel_tracker.seat_proof216(state, observation, seat)
        if stamp is None:
            return None
        name_hash = _digest([replay["table_id"], state.hand_id, seat, stamp])
        player = "panel216." + name_hash
    else:
        if (not row or getattr(row, "status", None) != "known" or type(row.player) is not int or row.player <= 0
                or not row.name or row.name != value(prefix+"name")
                or sum(value(f"seat.{s}.name") == row.name for s in SEATS) != 1):
            return None
        player, name_hash = row.player, _digest(row.name)
    if (value(prefix+"not_dealt", {"buy_in_or_approval_overlay_zero_stack"}) is not True
            or type(value(prefix+"bet")) is not int or value(prefix+"bet") != 0
            or value("identity.room_change") is True
            or any(fields.get(k) and fields[k].value for k in (
                "hand.settlement_banner", "hand.squid_settlement_animation", "hand.external_transfers"))
            or value("surface") != "table" or value("squid.remaining", COUNTERS) != left
            or len(owners) != 9 or owners[seat-1] != "present"
            or type(left) is not int or not 0 < left == 8-owners.count("present")):
        return None
    badges = []
    for s, owner in enumerate(owners, 1):
        key = f"squid.seat.{s}"
        if (owner not in BADGES or value(key, BADGES[owner]) != owner
                or value(f"seat.{s}.occupied") is not True
                or s != seat and getattr(fields.get(f"seat.{s}.not_dealt"), "value", None) is True):
            return None
        badges.append(fields[key].reason)
    direct = dict(binding=_binding(replay), evidence=state.evidence, street=state.street,
                  capture_ns=observation.capture_ns, source=observation.source_id,
                  calibration=observation.calibration_id, seat=seat, player=player,
                  name_sha256=name_hash, remaining=left, owners=list(owners),
                  badges=badges, counter=fields["squid.remaining"].reason,
                  dealt=sorted(dealt), not_dealt=True, bet=0)
    pair = dict(current=direct, prior=previous)
    if panel:
        replay["panel_seat216"] = player
    replay["round_evidence86"] = dict(pair, digest=_digest(pair))
    return direct


def _confirmed(state, replay, seats, owners, seat):
    from .squid86 import BADGES, COUNTERS

    proof = replay.get("round_evidence86")
    if not isinstance(proof, dict):
        return False
    try:
        now, prior = proof["current"], proof["prior"]
        if (not prior or _digest(dict(current=now, prior=prior)) != proof["digest"]
                or now["binding"] != _binding(replay) or now["evidence"] != state.evidence
                or now["street"] != state.street or now["owners"] != list(owners)
                or now["remaining"] != state.squid_remaining or now["seat"] != seat
                or now["dealt"] != sorted(seats) or now["not_dealt"] is not True or now["bet"] != 0
                or not state.seats or not all(s is True for s in state.seats)
                or state.contributions[seat-1] != 0 or owners[seat-1] != "present"
                or any(a["seat"] == seat for a in replay["panel_route"])
                or any(a["seat"] == seat for a in replay["actions"])):
            return False
        players = replay["reviewed_player_ids"]
        pid = now["player"]
        if "panel_seat216" in replay:
            if (len(now["name_sha256"])!=64 or pid != "panel216."+now["name_sha256"]
                    or replay["panel_seat216"] != pid):
                return False
        elif (type(pid) is not int or pid <= 0 or players.get(str(seat)) != pid
                or list(players.values()).count(pid) != 1 or not now["name_sha256"]):
            return False
        for entry in (prior, now):
            if (entry["counter"] not in COUNTERS or len(entry["badges"]) != 9 or
                    any(reason not in BADGES[value] for reason, value in zip(entry["badges"], owners))):
                return False
        return (all(now[k] == prior[k] for k in ("seat", "player", "name_sha256", "remaining",
                "owners", "source", "calibration", "dealt", "not_dealt", "bet"))
                and all(now["binding"][k] == prior["binding"][k] for k in
                        ("hand_id", "table_id", "hero_seat", "blinds"))
                and now["binding"]["frame"] > prior["binding"]["frame"]
                and now["binding"]["state_version"] > prior["binding"]["state_version"]
                and now["evidence"] != prior["evidence"]
                and 0 < now["capture_ns"]-prior["capture_ns"] < 2_000_000_000
                and STREETS.index(now["street"]) >= STREETS.index(prior["street"]))
    except (TypeError, ValueError, KeyError, IndexError, AttributeError):
        return False


def resolve(state, replay, dealt, bb):
    """Only called after binding the actual betting ledger."""
    if "dynamic164" in replay or "round_binding165" in replay:
        from .dynamic_ev165 import resolve as dynamic
        return dynamic(state, replay, dealt, bb)
    seats = set(dealt)
    owners, left = tuple(state.squid_owners or ()), state.squid_remaining
    holders = [s for s, x in enumerate(owners, 1) if x == "present"]
    missing = sorted(SEATS-seats)
    facts = dict(dealt=sorted(seats), not_dealt=missing, holders=holders, remaining=left)

    def stop(reason, detail):
        return None, dict(facts, status="blocked", reason=reason, round_seats=None, detail=detail)

    if len(seats) != len(dealt) or not seats <= SEATS or any(type(s) is not int for s in seats):
        return stop("participants_unknown", "本手发牌座位无法核实。")
    evidence = replay.get("squid_evidence86") or {}
    if (not isinstance(evidence, dict) or
            evidence.get("reason") in ("holder_conflict", "counter_badge_conflict", "settlement")):
        return stop("conflicting_evidence", "本轮标志变化或出现结算画面，等待重新核实。")
    if evidence.get("reason") == "nine_dealt_unconfirmed" and (
            not isinstance(evidence.get("owners"), (list, tuple))
            or tuple(evidence["owners"]) != owners or evidence.get("remaining") != left):
        return stop("conflicting_evidence", "原帧鱼标或剩余数与当前快照不符。")
    if "squid_proof101" in replay:
        from .squid_proof101 import validate
        eligible = (not missing and "round_evidence86" not in replay
                    and replay.get("game") == "classic-squid" and replay.get("hero_seat") == 1
                    and len(owners) == 9 and owners[0] is None)
        proof = validate(state, replay, dealt) if eligible else None
        if not proof:
            return stop("recovery_unverified", "本方鱼标补证未通过同帧核对。")
        owners = tuple(proof["owners"])
        holders = [s for s, x in enumerate(owners, 1) if x == "present"]
        facts.update(holders=holders, recovery101=proof)
    if len(owners) != 9 or any(x not in ("present", "absent") for x in owners):
        return stop("owners_unknown", "九席持鱼标志未全部确认。")
    if type(left) is not int:
        return stop("remaining_unknown", "剩余鱿鱼数未确认。")
    if not 0 < left == 8-len(holders):
        return stop("remaining_conflict", f"已持 {len(holders)} 席，剩余 {left} 条，与九人未结算轮次不符。")
    if missing:
        if len(missing) != 1 or not _confirmed(state, replay, seats, owners, missing[0]):
            return stop("participants_unknown", f"本手发牌 {len(seats)} 人，本轮九人资格未核实。")
        reason = "nine_round_eight_dealt"
        detail = f"九人参轮，本手八人发牌。{missing[0]} 号位已持鱼且未发牌，只参与轮末结算。"
        proof = replay["round_evidence86"]
        facts["evidence_frames"] = [proof[k]["binding"]["frame"] for k in ("prior", "current")]
        facts["player"] = proof["current"]["player"]
        facts["digest"] = proof["digest"]
    elif "recovery101" in facts:
        reason, detail = "nine_dealt_conservation", recovery_detail(facts["recovery101"])
    else:
        reason, detail = "nine_dealt", ""
    current = observed_round(owners, left, SEATS if missing else dealt, bb)
    return current, dict(facts, status="verified", reason=reason, round_seats=sorted(SEATS), detail=detail)
