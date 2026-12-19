"""Adapt legacy raw and normalized SQLite without modifying source files."""

from collections import Counter
from contextlib import closing
from pathlib import Path
import re
import sqlite3

from ..audit import hash_file, require_standalone
from .projection import opportunities, store_opportunities
from .store import audit_event, confirm_alias, digest, ensure_player, json_text, resolve, transaction, utc_now


def source_rows(db, query, parameters=()):
    return [dict(row) for row in db.execute(query, parameters)]


def columns(db, table):
    return {row[1] for row in db.execute(f"PRAGMA table_info({table})")}


def adapter_for(db):
    hands = columns(db, "hands")
    if "hand_id" not in hands:
        raise ValueError("Unrecognized legacy hands table.")
    roster, actions = columns(db, "hand_players"), columns(db, "actions")
    if not {"hand_id"} <= roster or not {"hand_id", "street", "action"} <= actions:
        raise ValueError("Unrecognized legacy player/action tables.")
    if {"player_id"} <= roster and {"player_id", "record_order"} <= actions:
        if not {"player_id", "display_name"} <= columns(db, "players"):
            raise ValueError("Normalized source is missing its player directory.")
        return "legacy_normalized", "player_id", "record_order"
    if {"player_name"} <= roster and {"player_name", "action_id"} <= actions:
        return "legacy_raw", "player_name", "action_id"
    raise ValueError("Unrecognized legacy player/action keys.")


def blind_pair(hand):
    label = re.fullmatch(r"(\d+)\s*/\s*(\d+)", str(hand.get("table_blinds", "")))
    explicit = hand.get("small_blind"), hand.get("big_blind")
    if label:
        parsed = tuple(map(int, label.groups()))
        if any(value is not None and value != parsed[i] for i, value in enumerate(explicit)):
            return None, None
        if parsed[1] > parsed[0] > 0:
            return parsed
    if all(type(value) is int for value in explicit) and explicit[1] > explicit[0] > 0:
        return explicit
    return None, None


def canonical_player_name(raw, key, players):
    identity = raw[key]
    name = players.get(identity, {}).get("display_name") if key == "player_id" else identity
    return name if isinstance(name, str) and name.strip() else None


def stable_timestamp(hand):
    # Preserve the recorded wall time. No timezone is assigned to a legacy record.
    timestamp = hand.get("start_time")
    return timestamp if isinstance(timestamp, str) and timestamp.strip() else None


def fingerprint(hand, names, small, big):
    stamp = stable_timestamp(hand)
    room = hand.get("room")
    if not (stamp and re.fullmatch(r"\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(?:\.\d+)?", stamp)
            and room and len(names) >= 2 and all(names)):
        return None
    return digest([str(room), stamp.replace(" ", "T"), small, big, sorted(names), hand.get("board")])


def mark_candidates(db, hand_id, platform, locator, external, fingerprint):
    matches = db.execute(
        """SELECT h.id,h.external_key FROM hands h JOIN sources s ON s.id=h.source_id
           WHERE s.platform=? AND s.locator<>?
             AND (h.external_key=? OR (? IS NOT NULL AND h.dedup_key=?)) ORDER BY h.id""",
        (platform, locator, external, fingerprint, fingerprint),
    )
    count = 0
    for other, key in matches:
        reason = "same_legacy_key" if key == external else "same_room_wall_time_board_and_roster"
        db.execute("INSERT INTO duplicate_reviews(first_hand,second_hand,status,reason) VALUES(?,?,'suspected',?)",
                   (*sorted((hand_id, other)), reason))
        count += 1
    return count


def import_hand(db, source_id, locator, platform, hand, roster, actions, identity_key, players,
                reviewed_evidence, report):
    external = hand["hand_id"]
    if external is None or not str(external).strip():
        raise ValueError("Legacy hand key is empty.")
    external = str(external)
    names = [canonical_player_name(row, identity_key, players) for row in roster]
    player_rows = {row[identity_key]: players[row[identity_key]]
                   for row in roster + actions if row[identity_key] in players}
    raw = {"hand": hand, "hand_players": roster, "actions": actions,
           "players": list(player_rows.values())}
    content = digest(raw)
    stored = db.execute(
        """SELECT h.id,h.content_hash FROM hands h JOIN sources s ON s.id=h.source_id
           WHERE s.platform=? AND s.locator=? AND h.external_key=?""",
        (platform, locator, external),
    ).fetchone()
    if stored is not None:
        if stored["content_hash"] == content:
            report["skipped"] += 1
        else:
            report["conflicts"].append(external)
            audit_event(db, "source_key_conflict", {"incoming_hash": content, "existing_hash": stored["content_hash"],
                                                   "incoming": raw}, source_id=source_id,
                        hand_id=stored["id"], external_key=external)
        return

    small, big = blind_pair(hand)
    squid = hand.get("squid_game")
    mode = {0: "standard", 1: "classic_squid"}.get(squid) if type(squid) is int else None
    room = hand.get("room")
    stamp = stable_timestamp(hand)
    signature = fingerprint(hand, names, small, big)
    status = "verified" if reviewed_evidence and hand.get("board_reliability") == "verified" else "pending"
    hand_id = db.execute(
        """INSERT INTO hands(source_id,external_key,content_hash,legacy_source,table_key,timestamp_raw,
                             sb,bb,mode,board_raw,raw_json,dedup_key,review_status)
           VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (source_id, external, content, hand.get("source"), str(room) if room is not None else None, stamp,
         small, big, mode, hand.get("board"), json_text(raw), signature, status),
    ).lastrowid
    report["inserted"] += 1
    report[status] += 1
    if status == "verified":
        audit_event(db, "reviewed_legacy_source", {"evidence": reviewed_evidence}, source_id=source_id,
                    hand_id=hand_id, external_key=external)
    ordinals = {}
    player_ids = set()
    for ordinal, (row, name) in enumerate(zip(roster, names), 1):
        ordinals[row[identity_key]] = ordinal
        if name is None:
            audit_event(db, "missing_player_name", {"row": row}, source_id=source_id, hand_id=hand_id)
            name = ""
            player_id = None
        else:
            identity = resolve(db, platform, name)
            if identity["status"] == "ambiguous":
                report["nickname_candidates"][name] = identity["candidates"]
                audit_event(db, "nickname_needs_confirmation", {"name": name, "candidates": identity["candidates"]},
                            source_id=source_id, hand_id=hand_id)
                player_id = None
            else:
                player_id = identity["player_id"] or ensure_player(db, platform, name)
        if player_id in player_ids:
            raise ValueError(f"Same verified identity appears twice in hand {external}.")
        if player_id is not None:
            player_ids.add(player_id)
        db.execute("""INSERT INTO roster(hand_id,ordinal,player_id,observed_name,position,hole_cards_raw)
                      VALUES(?,?,?,?,?,?)""",
                   (hand_id, ordinal, player_id, name, row.get("position"), row.get("hole_cards")))
    projected = []
    for seq, row in enumerate(actions, 1):
        ordinal = ordinals.get(row[identity_key])
        if ordinal is None:
            audit_event(db, "unmatched_action_actor", {"seq": seq, "row": row},
                        source_id=source_id, hand_id=hand_id)
        inferred = row.get("is_inferred")
        provenance = {0: "imported", 1: "inferred"}.get(inferred, "unknown")
        amount = row.get("amount")
        # The legacy amount can be raise-to, delta, or a screen number. Keep only its raw value.
        db.execute("""INSERT INTO events(hand_id,seq,roster_ordinal,street,kind,raw_amount,raw_json,provenance)
                      VALUES(?,?,?,?,?,?,?,?)""",
                   (hand_id, seq, ordinal, row["street"], row["action"], json_text(amount),
                    json_text(row), provenance))
        projected.append({"player": ordinal, "street": row["street"], "kind": row["action"],
                          "raw_amount": amount, "provenance": provenance})
    rows, reason = opportunities(set(ordinals.values()), projected, small, big)
    store_opportunities(db, hand_id, rows)
    if reason or mode is None:
        reason = reason or "unknown_game_mode"
        report["opportunity_exclusions"][reason] += 1
        audit_event(db, "preflop_opportunities_unconfirmed", {"reason": reason},
                    source_id=source_id, hand_id=hand_id)
    notes = hand.get("notes")
    if notes and any(term in notes for term in ("抽水", "边池", "邊池", "rake", "side pot")):
        audit_event(db, "settlement_lead_unverified", {"legacy_notes": notes}, source_id=source_id, hand_id=hand_id)
    report["duplicate_candidates"] += mark_candidates(db, hand_id, platform, locator, external, signature)


def import_legacy(destination: Path, source: Path, platform="wepoker", *, dry_run=False,
                  reviewed_evidence=None):
    source = source.resolve(strict=True)
    destination = destination.resolve()
    if source == destination or destination.exists() and source.samefile(destination):
        raise ValueError("The destination must be separate from the source.")
    if not platform.strip() or (reviewed_evidence is not None and not reviewed_evidence.strip()):
        raise ValueError("Platform and any review evidence must be nonempty.")
    require_standalone(source)
    before = hash_file(source)
    report = {"source": str(source), "sha256": before, "dry_run": dry_run,
              "inserted": 0, "skipped": 0, "pending": 0, "verified": 0,
              "duplicate_candidates": 0, "nickname_candidates": {}, "conflicts": [],
              "opportunity_exclusions": Counter(), "verified_aliases": 0, "orphan_rows": {}}
    uri = source.as_uri()+"?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True)) as legacy, transaction(destination, dry_run=dry_run) as db:
        legacy.row_factory = sqlite3.Row
        legacy.execute("PRAGMA query_only=ON")
        if [row[0] for row in legacy.execute("PRAGMA integrity_check")] != ["ok"]:
            raise ValueError("Source SQLite failed integrity_check.")
        adapter, key, order = adapter_for(legacy)
        if reviewed_evidence and adapter != "legacy_normalized":
            raise ValueError("Only a normalized, explicitly reviewed source can seed verified status.")
        report["adapter"] = adapter
        locator = str(source)
        db.execute("""INSERT INTO sources(locator,sha256,adapter,platform,imported_utc)
                      VALUES(?,?,?,?,?) ON CONFLICT(platform,locator,sha256) DO NOTHING""",
                   (locator, before, adapter, platform, utc_now()))
        source_id = db.execute("SELECT id FROM sources WHERE platform=? AND locator=? AND sha256=?",
                               (platform, locator, before)).fetchone()[0]
        players = {row["player_id"]: row for row in source_rows(legacy, "SELECT * FROM players")} if (
            adapter == "legacy_normalized") else {}
        for table, sequence in (("hand_players", key), ("actions", order)):
            orphans = source_rows(legacy, f"""SELECT t.* FROM {table} t
                LEFT JOIN hands h ON h.hand_id=t.hand_id WHERE h.hand_id IS NULL
                ORDER BY t.hand_id,t.{sequence}""")
            report["orphan_rows"][table] = len(orphans)
            for index, row in enumerate(orphans):
                audit_event(db, "orphan_source_row", {"table": table, "index": index, "row": row},
                            source_id=source_id, external_key=row["hand_id"])
        if reviewed_evidence and {"alias", "player_id"} <= columns(legacy, "player_aliases"):
            for alias in source_rows(legacy, "SELECT alias,player_id FROM player_aliases ORDER BY alias"):
                canonical = players[alias["player_id"]]["display_name"]
                ensure_player(db, platform, canonical)
                status = confirm_alias(db, platform, alias["alias"], canonical, reviewed_evidence,
                                       source_id=source_id)
                report["verified_aliases"] += status == "confirmed"
        for row in legacy.execute("SELECT * FROM hands ORDER BY hand_id"):
            hand = dict(row)
            roster = source_rows(legacy, f"SELECT * FROM hand_players WHERE hand_id=? ORDER BY {key}",
                                 (hand["hand_id"],))
            actions = source_rows(legacy, f"SELECT * FROM actions WHERE hand_id=? ORDER BY {order}",
                                  (hand["hand_id"],))
            import_hand(db, source_id, locator, platform, hand, roster, actions, key, players,
                        reviewed_evidence, report)
        require_standalone(source)
        report["sha256_after"] = hash_file(source)
        if report["sha256_after"] != before:
            raise ValueError("Source bytes changed during import. Transaction rolled back.")
        report["bytes_unchanged"] = True
    return report
