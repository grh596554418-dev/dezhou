"""Auditable action and revealed-card profiles. Read-only projections of reviewed hands."""
from collections import Counter, defaultdict
from itertools import groupby
import json
import re

from .profiles import held_hand_ids, metric, responses
from .projection import opportunities
from .reviewed import STREETS
from ..seat_rules import PREFLOP_POSITIONS as EARLY_POSITIONS, positions_by_seat
from .reveal_analysis import analyze_reveal
from .store import resolve


DECISIONS = {"fold", "check", "call", "bet", "raise"}
METRICS = ("vpip", "pfr", "fold_to_first_raise", "limper_fold_to_first_raise",
           "bb_fold_to_first_raise", "flop_cbet", "turn_barrel")


def decode(value):
    return json.loads(value) if value else None


def _raw_amount(event):
    # Older exports stored Python's absent-value spelling for no-chip actions.
    if (event["kind"] in ("fold", "check") and event["raw_amount"] == "None"
            and event["amount"] in (None, 0)):
        return None
    return decode(event["raw_amount"])


def cards(value, lengths):
    values = value.split(",") if isinstance(value, str) else value
    if not isinstance(values, (list, tuple)) or len(values) not in lengths:
        return None
    if not all(isinstance(card, str) and re.fullmatch("(?:10|[2-9TJQKA])[cdhs]", card.strip()) for card in values):
        return None
    normalized = tuple(card.strip().replace("10", "T") for card in values)
    return normalized if len(set(normalized)) == len(normalized) else None


REVEAL_KINDS = ("showdown", "voluntary")
METRIC_STREETS = dict.fromkeys(METRICS, "preflop") | {
    "flop_cbet": "flop", "turn_barrel": "turn",
}


def opponent_reveals(row, raw, settlement, board, confirmed, hero_id):
    legacy = raw.get("hand_players") or []
    index = row["ordinal"] - 1
    role = legacy[index] if index < len(legacy) else {}
    legacy_hand = raw.get("hand")
    hero = legacy_hand.get("hero_name") if isinstance(legacy_hand, dict) else None
    if (row["player_id"] == hero_id or row["observed_name"] == hero or row["canonical_name"] == hero
            or role.get("sample_role") == "hero"):
        return ()
    found = {}

    def add(kind, value, basis, frames, evidence=None):
        hand = cards(value, (2,))
        if hand and board is not None and set(hand) & set(board):
            hand = None
        found[kind] = dict(kind=kind, cards=sorted(hand) if hand else None, basis=basis,
                           frames=frames, evidence=evidence)

    seat = str(row["seat"])
    recorded = settlement.get("cards") or {}
    if settlement.get("showdown") is True and seat in recorded:
        add("showdown", recorded[seat], "reviewed_replay_showdown", settlement.get("frames"))
    if (role.get("sample_role") == "showdown" and role.get("hole_cards") == row["hole_cards_raw"]
            and cards(row["hole_cards_raw"], (1, 2))):
        add("showdown", row["hole_cards_raw"], "legacy_showdown_role", None)
    for event in confirmed:
        add(event["kind"], event["cards"], "confirmed_reveal", decode(event["frames_json"]), event["evidence"])
    return found.values()


def record_reveal(db, hand, ordinal, kind, value, evidence, frames):
    """Record an explicitly reviewed show event on a verified hand."""
    from .store import audit_event, json_text

    row = db.execute("""SELECT r.*,h.board_raw,h.review_status FROM roster r JOIN hands h ON h.id=r.hand_id
                        WHERE r.hand_id=? AND r.ordinal=?""", (hand, ordinal)).fetchone()
    if row is None or row["review_status"] != "verified" or row["dealt"] == 0:
        raise ValueError("A reveal needs a dealt roster entry on a verified hand.")
    hole = cards(value, (2,)) if value is not None else None
    board = cards(row["board_raw"], (3, 4, 5)) or ()
    if (kind not in REVEAL_KINDS or not evidence.strip() or (value is not None and not hole)
            or hole and set(hole) & set(board)
            or any(type(frame) is not int or frame < 0 for frame in frames)):
        raise ValueError("Provide a valid reveal type, evidence, optional pair and nonnegative frames.")
    pair = ",".join(sorted(hole)) if hole else None
    frames_json = json_text(sorted(set(frames)))
    existing = db.execute("""SELECT cards,evidence,frames_json FROM opponent_reveals
                             WHERE hand_id=? AND roster_ordinal=? AND kind=?""", (hand, ordinal, kind)).fetchone()
    if existing and tuple(existing) == (pair, evidence, frames_json):
        return "skipped"
    if existing and existing["cards"] is not None and existing["cards"] != pair:
        raise ValueError("Existing confirmed cards conflict with this evidence.")
    db.execute("""INSERT INTO opponent_reveals VALUES(?,?,?,?,?,?)
                  ON CONFLICT(hand_id,roster_ordinal,kind) DO UPDATE
                  SET cards=excluded.cards,evidence=excluded.evidence,frames_json=excluded.frames_json""",
               (hand, ordinal, kind, pair, evidence, frames_json))
    audit_event(db, "opponent_reveal_reviewed",
                dict(ordinal=ordinal, kind=kind, cards=pair, evidence=evidence, frames=sorted(set(frames))),
                hand_id=hand)
    return "confirmed"


def positions(rows, button):
    by_seat = {row["seat"]: row["ordinal"] for row in rows}
    if None not in by_seat and button in by_seat and 2 <= len(by_seat) <= 9:
        labels = positions_by_seat(button,by_seat,heads_up_button="BTN/SB")
        return {by_seat[seat]: label for seat,label in labels.items()}
    return {row["ordinal"]: row["position"] for row in rows}


def observed_positions(rows, button, preflop):
    """Require a complete layout and both blind posts before learning a position."""
    physical = [r["seat"] for r in rows]
    n = len(physical)
    if not 2 <= n <= 9 or len(preflop) < 2:
        return None
    if all(s is None for s in physical):
        labels = {r["ordinal"]: ("BTN" if r["position"] == "D" else r["position"]) for r in rows}
        if n == 2:
            labels = {k: "BTN/SB" if v in ("SB", "BTN", "BTN / SB") else v for k,v in labels.items()}
    elif (any(type(s) is not int or not 1 <= s <= 9 for s in physical)
          or len(set(physical)) != n or button not in physical):
        return None
    else:
        labels = positions(rows, button)
    expected = {"BTN/SB", "BB"} if n == 2 else {"SB", "BB", "BTN", *EARLY_POSITIONS[n]}
    posts = [(e["kind"], labels.get(e["roster_ordinal"])) for e in preflop[:2]]
    if set(labels.values()) != expected or posts != [("blind", "BTN/SB" if n == 2 else "SB"), ("blind", "BB")]:
        return None
    return labels


def action_samples(rows, streets, held, board, settlement):
    """Yield denominator events and distinguish missing evidence from no opportunity."""
    result = defaultdict(dict)
    problems = set()
    roster = {row["ordinal"] for row in rows}
    if held:
        return result, {"review_hold"}
    preflop = streets["preflop"]

    prepared = [dict(street="preflop", player=e["roster_ordinal"], kind=e["kind"],
                     raw_amount=_raw_amount(e),
                     provenance="imported" if settlement and e["provenance"] == "inferred" else e["provenance"])
                for e in preflop if e["kind"] != "refund"]
    projected, reason = opportunities(roster, prepared, rows[0]["sb"], rows[0]["bb"])
    preflop = [e for e in preflop if e["kind"] != "refund"]
    decisions = defaultdict(list)
    for event in preflop:
        if event["kind"] in DECISIONS:
            decisions[event["roster_ordinal"]].append(event)
    existing = {r["ordinal"]: (r["vpip"], r["pfr"]) for r in rows if r["vpip"] is not None}
    for ordinal, vpip, pfr in projected:
        existing.setdefault(ordinal, (vpip, pfr))
    for ordinal, (vpip, pfr) in existing.items():
        line = decisions[ordinal]
        for key, hit, kinds in (("vpip", vpip, {"call", "raise"}), ("pfr", pfr, {"raise"})):
            seq = next((e["seq"] for e in line if e["kind"] in kinds), None) if hit else (
                line[0]["seq"] if line else None)
            result[ordinal][key] = (bool(hit), seq)
    if reason:
        return result, {reason}

    line = [(e["roster_ordinal"], e["kind"]) for e in preflop]
    for index, ordinal, role, kind in responses(line):
        key = "limper_fold_to_first_raise" if role == "limper" else "bb_fold_to_first_raise"
        result[ordinal][key] = (kind == "fold", preflop[index]["seq"])
    raised = False
    seen = set()
    for (ordinal, kind), event in zip(line, preflop):
        if raised and kind in {"fold", "call", "raise"} and ordinal not in seen:
            result[ordinal]["fold_to_first_raise"] = (kind == "fold", event["seq"])
            seen.add(ordinal)
        if kind == "raise":
            if raised:
                break
            raised = True

    if board is None:
        return result, problems | {"board_missing_or_invalid"}
    aggressor = next((e["roster_ordinal"] for e in reversed(preflop) if e["kind"] == "raise"), None)
    folded = {e["roster_ordinal"] for e in preflop if e["kind"] == "fold"}
    if not aggressor or aggressor in folded or not board:
        return result, problems

    def opportunity(street, key):
        for event in streets[street]:
            kind = event["kind"]
            if kind == "refund":
                continue
            if (event["roster_ordinal"] not in roster or event["provenance"] == "unknown"
                    or kind not in DECISIONS):
                problems.add(street + "_action_type_unresolved")
                return None
            if event["roster_ordinal"] == aggressor and kind in {"check", "bet"}:
                result[aggressor][key] = (kind == "bet", event["seq"])
                return kind == "bet"
            if kind in {"bet", "raise", "call"}:
                return None
        if not streets[street] or any(event["kind"] in {"check", "refund"} for event in streets[street]):
            problems.add(street + "_decision_missing")
        return None

    flop_bet = opportunity("flop", "flop_cbet")
    if (len(board) >= 4 and flop_bet and
            not any(e["kind"] in {"raise", "allin", "all_in"} for e in streets["flop"])):
        opportunity("turn", "turn_barrel")
    return result, problems


def report(db, platform, *, player=None, game=None, details=False, position=None, played=(), reveal_kind=None,
           before_utc=None, exclude_sha=None, observed_only=False):
    params = [platform]
    where = "platform=?"
    if game:
        where += " AND (sb,bb,mode)=(?,?,?)"
        params.extend(game)
    if player is not None:
        where += " AND hand_id IN (SELECT hand_id FROM roster WHERE player_id=?)"
        params.append(player)
    if before_utc is not None:
        from .response_models import HELD_OUT_ALIASES, HELD_OUT_SOURCES
        aliases = sorted(HELD_OUT_ALIASES)
        sources = sorted(HELD_OUT_SOURCES)
        alias_marks = ",".join("?" for _ in aliases)
        source_marks = ",".join("?" for _ in sources)
        where += f""" AND NOT EXISTS (SELECT 1 FROM hands h JOIN sources src ON src.id=h.source_id
                     WHERE h.id=profile_roster.hand_id AND
                     (h.legacy_source IN ({alias_marks}) OR src.sha256 IN ({source_marks})))"""
        params.extend(aliases+sources)
        where += """ AND COALESCE(
            CASE WHEN json_extract(raw_json,'$.ended_utc') LIKE '%Z'
                   OR json_extract(raw_json,'$.ended_utc') LIKE '%+00:00'
                 THEN julianday(json_extract(raw_json,'$.ended_utc')) END,
            (SELECT MIN(julianday(a.created_utc)) FROM audits a
             WHERE a.hand_id=profile_roster.hand_id AND a.code IN
                   ('reviewed_legacy_source','reviewed_capture_hand','verified_replay_auto_import'))
        ) < ?
        AND NOT EXISTS (SELECT 1 FROM audits correction
            WHERE correction.hand_id=profile_roster.hand_id AND correction.code='reviewed_preflop_seats_corrected'
              AND julianday(correction.created_utc) >= ?)"""
        cutoff = db.execute("SELECT julianday(?)", (before_utc,)).fetchone()[0]
        params.extend((cutoff, cutoff))
    if exclude_sha:
        where += """ AND source_id NOT IN (SELECT id FROM sources WHERE sha256=?)
                     AND NOT EXISTS (SELECT 1 FROM duplicate_reviews d
                        JOIN hands h ON h.id=CASE WHEN d.first_hand=profile_roster.hand_id
                                                   THEN d.second_hand ELSE d.first_hand END
                        JOIN sources s ON s.id=h.source_id
                        WHERE profile_roster.hand_id IN (d.first_hand,d.second_hand)
                          AND d.status<>'distinct' AND s.sha256=?)"""
        params.extend((exclude_sha, exclude_sha))
    if observed_only:
        # Inferred replay events can validate settlement. They must not
        # silently become labelled observations in the live training prior.
        # A calculated refund contains no voluntary decision.
        where += """ AND NOT EXISTS (SELECT 1 FROM events e WHERE e.hand_id=profile_roster.hand_id
                        AND e.kind <> 'refund' AND e.provenance IS NOT 'imported')
                     AND NOT EXISTS (SELECT 1 FROM roster r WHERE r.hand_id=profile_roster.hand_id
                        AND (r.dealt IS NULL OR (r.dealt=1 AND r.player_id IS NULL)))
                     AND NOT EXISTS (SELECT 1 FROM roster r WHERE r.hand_id=profile_roster.hand_id
                        AND r.dealt=1 GROUP BY r.player_id HAVING count(*)>1)"""
        if exclude_sha:
            where += """ AND NOT EXISTS (SELECT 1 FROM audits a WHERE a.hand_id=profile_roster.hand_id
                        AND a.code='reviewed_preflop_seats_corrected'
                        AND json_extract(a.details_json,'$.video_sha256')=?)"""
            params.append(exclude_sha)
    selection = f"SELECT * FROM profile_roster WHERE {where}"
    held = held_hand_ids(db)
    events = defaultdict(lambda: {street: [] for street in STREETS})
    for event in db.execute(f"""SELECT e.* FROM events e
            JOIN (SELECT DISTINCT hand_id FROM ({selection})) h USING(hand_id)
            ORDER BY e.hand_id,e.seq""", params):
        if event["street"] in STREETS:
            events[event["hand_id"]][event["street"]].append(event)

    reveals = defaultdict(list)
    reveal_cutoff = ""
    reveal_params = list(params)
    if before_utc is not None:
        reveal_cutoff = """ WHERE EXISTS (SELECT 1 FROM audits a
            WHERE a.hand_id=x.hand_id AND a.code='opponent_reveal_reviewed'
              AND json_extract(a.details_json,'$.ordinal')=x.roster_ordinal
              AND json_extract(a.details_json,'$.kind')=x.kind
              AND json_extract(a.details_json,'$.cards') IS x.cards
              AND julianday(a.created_utc)<julianday(?))"""
        reveal_params.append(before_utc)
    for event in db.execute(f"""SELECT x.* FROM opponent_reveals x
            JOIN (SELECT DISTINCT hand_id FROM ({selection})) h USING(hand_id)""" + reveal_cutoff, reveal_params):
        reveals[event["hand_id"], event["roster_ordinal"]].append(event)
    hero_id = resolve(db, platform, "Zoom11", suggest=False)["player_id"]
    groups = {}
    for hand, group in groupby(db.execute(selection+" ORDER BY hand_id,ordinal", params),
                               key=lambda r: r["hand_id"]):
        rows = list(group)
        first = rows[0]
        raw = decode(first["raw_json"]) or {}
        settlement = decode(first["settlement_json"]) or {}
        streets = events[hand]
        board = cards(first["board_raw"], (3, 4, 5)) if first["board_raw"] else (
            None if any(streets[street] for street in STREETS[1:]) else ())
        if observed_only:
            seat_positions = observed_positions(rows, first["button_seat"], streets["preflop"])
            if not seat_positions or hand in held:
                continue
        else:
            seat_positions = positions(rows, first["button_seat"])
        actions, problems = action_samples(rows, streets, hand in held, board, settlement)
        by_ordinal = {row["ordinal"]: row for row in rows}
        by_street = {street: [{"seq": e["seq"], "seat": by_ordinal[e["roster_ordinal"]]["seat"]
                              if e["roster_ordinal"] in by_ordinal else None,
                              "ordinal": e["roster_ordinal"], "kind": e["kind"], "amount": e["amount"],
                              "raw_amount": _raw_amount(e), "amount_semantics": e["amount_semantics"],
                              "provenance": e["provenance"]}
                             for e in streets[street]] for street in STREETS}
        for row in rows:
            if player is not None and row["player_id"] != player:
                continue
            key = row["player_id"], row["sb"], row["bb"], row["mode"]
            if key not in groups:
                groups[key] = dict(player_id=key[0], canonical_name=row["canonical_name"], sb=key[1], bb=key[2],
                                   mode=key[3], reviewed_hands=0, excluded_or_incomplete_action_hands=0,
                                   missing_reasons=Counter(), reveal_counts={kind: Counter(events=0, known_cards=0, unknown_cards=0)
                                                                          for kind in REVEAL_KINDS},
                                   metrics={m: [] for m in METRICS}, revealed=[])
            g = groups[key]
            g["reviewed_hands"] += 1
            if observed_only:
                g.setdefault("observed_hands", []).append(hand)
            if problems:
                g["excluded_or_incomplete_action_hands"] += 1
                g["missing_reasons"].update(problems)
            ordinal = row["ordinal"]
            recorded_position = seat_positions.get(ordinal)
            if position is None or recorded_position == position:
                for name, (hit, seq) in actions[ordinal].items():
                    g["metrics"][name].append((hand, hit, seq, recorded_position))
            if hand in held:
                continue
            confirmed = opponent_reveals(row, raw, settlement, board, reveals[hand, ordinal], hero_id)
            for reveal in confirmed:
                counts = g["reveal_counts"][reveal["kind"]]
                counts["events"] += 1
                counts["known_cards" if reveal["cards"] else "unknown_cards"] += 1
                if reveal_kind and reveal["kind"] != reveal_kind:
                    continue
                if position is not None and recorded_position != position:
                    continue
                own_actions = {street: [a["kind"] for a in historic if a["ordinal"] == ordinal]
                               for street, historic in by_street.items()}
                route = iter((street, kind) for street in STREETS for kind in own_actions[street])
                if any(not any(step == condition for step in route) for condition in played):
                    continue
                boards = {street: board[:size] if board is not None and len(board) >= size else None
                          for street, size in zip(STREETS, (0, 3, 4, 5))}
                g["revealed"].append(dict(
                    reveal, hand_id=hand, source_id=row["source_id"], seat=row["seat"], ordinal=ordinal,
                    position=recorded_position, own_actions=own_actions, board=boards, actions=by_street,
                    **({"street_analysis": analyze_reveal(reveal["cards"], boards, by_street, ordinal, row["bb"])}
                       if details else {})))

    for g in sorted(groups.values(), key=lambda g: (g["canonical_name"], g["sb"], g["bb"], g["mode"])):
        g["action_opportunities"] = sum(len(rows) for rows in g["metrics"].values())
        metrics = {}
        for name, samples in g["metrics"].items():
            positions_count = defaultdict(lambda: [0, 0])
            for _, hit, _, pos in samples:
                counts = positions_count[pos or "unknown"]
                counts[0] += hit
                counts[1] += 1
            item = dict(metric(sum(hit for _, hit, _, _ in samples), len(samples)),
                        street=METRIC_STREETS[name],
                        by_position={key: metric(*counts) for key, counts in sorted(positions_count.items())})
            if details:
                item["samples"] = [{"hand_id": hand, "hit": hit, "seq": seq, "position": pos}
                                   for hand, hit, seq, pos in samples]
            metrics[name] = item
        g["metrics"] = metrics
        shown = Counter((row["kind"], tuple(row["cards"])) for row in g["revealed"] if row["cards"])
        g["confirmed_showdowns"] = g["reveal_counts"]["showdown"]["events"]
        g["matching_reveals"] = len(g["revealed"])
        g["matching_showdowns"] = sum(row["kind"] == "showdown" for row in g["revealed"])
        g["shown_combinations"] = [dict(kind=kind, cards=pair, count=count)
                                   for (kind, pair), count in sorted(shown.items())]
        if not details:
            del g["revealed"]
        yield g
