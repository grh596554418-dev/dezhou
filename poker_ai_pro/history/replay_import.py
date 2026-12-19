"""Import verified replay hands after the end of a video."""

from contextlib import closing
import json
import re

from .response_models import GAME, refresh, snapshot
from .store import audit_event, connect, ensure_player, resolve, transaction, utc_now


def _copy_rows(source, target, table, old_id, new_id, transform=None):
    rows = source.execute(f"SELECT * FROM {table} WHERE hand_id=?", (old_id,))
    for row in rows:
        values = dict(row)
        values["hand_id"] = new_id
        if transform:
            transform(values)
        columns = ",".join(values)
        markers = ",".join("?" for _ in values)
        target.execute(f"INSERT INTO {table} ({columns}) VALUES ({markers})", tuple(values.values()))


def _action_signature(db, hand_id):
    return tuple(tuple(row) for row in db.execute("""
        SELECT roster_ordinal, street, kind, amount FROM events
        WHERE hand_id=? AND kind IN ('fold','check','call','bet','raise','allin','all_in')
        ORDER BY seq""", (hand_id,)))


def _sheet_duplicate(source, target, hand):
    """Match manual video sheets even when uncalled bets were counted as payouts."""
    board = hand["board_raw"] or ""
    if not re.fullmatch(r"[2-9TJQKA][cdhs](?:,[2-9TJQKA][cdhs]){2,4}", board):
        return False
    if len(set(board.split(","))) != len(board.split(",")):
        return False
    locator = source.execute("SELECT locator FROM sources WHERE id=?", (hand["source_id"],)).fetchone()
    session = re.search(r"(?:^|/)([0-9]{8}_[0-9]{4})[0-9]{2}_[0-9a-f]{8}/video\.mp4$",
                        locator[0].replace("\\", "/") if locator and locator[0] else "")
    if not session:
        return False
    result = json.loads(hand["settlement_json"] or "null")
    if not isinstance(result, dict):
        return False
    winner, net = result.get("winner"), result.get("net")
    if type(winner) is not int or not 1 <= winner <= 9 or type(net) not in (int, float) or net <= 0:
        return False
    names = source.execute("SELECT observed_name FROM roster WHERE hand_id=? AND seat=?",
                           (hand["id"], winner)).fetchall()
    if len(names) != 1 or not names[0][0]:
        return False
    for path, settlement in target.execute("""
        SELECT s.locator,h.settlement_json FROM hands h JOIN sources s ON s.id=h.source_id
        WHERE s.platform='wepoker' AND h.sb=? AND h.bb=? AND h.mode=? AND h.board_raw=?
        """, (hand["sb"], hand["bb"], hand["mode"], board)):
        if not (path or "").lower().endswith(".xlsx#video_" + session[1]):
            continue
        parsed = json.loads(settlement or "null")
        nets = parsed.get("observed_net") if isinstance(parsed, dict) else None
        if isinstance(nets, dict):
            value = nets.get(names[0][0])
            if type(value) in (int, float) and value == net:
                return True
    return False


def _duplicate(source, target, hand, source_hash):
    signature = _action_signature(source, hand["id"])
    candidates = target.execute("""
        SELECT h.id,h.content_hash,h.external_key,h.raw_json,h.dedup_key,s.sha256
        FROM hands h JOIN sources s ON s.id=h.source_id
        WHERE s.platform='wepoker' AND
          (s.sha256=? OR h.content_hash=? OR
           (h.sb=? AND h.bb=? AND h.mode=? AND COALESCE(h.board_raw,'')=COALESCE(?,'')))""",
        (source_hash, hand["content_hash"], hand["sb"], hand["bb"], hand["mode"], hand["board_raw"]))
    raw = json.loads(hand["raw_json"])
    for candidate in candidates:
        if candidate["content_hash"] == hand["content_hash"]:
            return True
        if hand["dedup_key"] and candidate["dedup_key"] == hand["dedup_key"]:
            return True
        if candidate["sha256"] == source_hash:
            if candidate["external_key"] == hand["external_key"]:
                return True
            earlier = json.loads(candidate["raw_json"])
            start, end = earlier.get("start"), earlier.get("end_frame")
            if start is None:
                frames = earlier.get("review", {}).get("frames", ())
                if frames:
                    start, end = min(frames), max(frames)
            if all(isinstance(value, int) for value in (start, end, raw.get("start"), raw.get("end_frame"))):
                if max(start, raw["start"]) <= min(end, raw["end_frame"]):
                    return True
            elif signature and signature == _action_signature(target, candidate["id"]):
                return True
        elif signature and signature == _action_signature(target, candidate["id"]):
            return True
    return _sheet_duplicate(source, target, hand)


def import_verified(archive, destination, hand_ids, *, guard=None, target_guard=None, duplicate_check=None):
    counts = {"inserted": 0, "skipped": 0}
    if not hand_ids:
        return counts
    if archive.resolve() == destination.resolve() or not destination.is_file():
        raise ValueError("Formal history needs a separate existing database.")
    with closing(connect(archive, read_only=True)) as source, transaction(destination) as target:
        source.execute("BEGIN")
        before_model = None
        for old_id in sorted(set(hand_ids)):
            hand = source.execute("""
                SELECT * FROM hands WHERE id=? AND review_status='verified' AND settlement_json IS NOT NULL
                """, (old_id,)).fetchone()
            if hand is None:
                if guard is not None:
                    raise ValueError("Verified recording evidence is no longer present.")
                continue
            origin = source.execute("SELECT * FROM sources WHERE id=?", (hand["source_id"],)).fetchone()
            if guard is not None:
                guard(source, hand, origin)
            if target_guard is not None and target_guard(source,target,hand,origin):
                counts["skipped"] += 1
                continue
            if (origin["platform"] != "wepoker"
                    or (duplicate_check or _duplicate)(source, target, hand, origin["sha256"])
                    or (duplicate_check and _sheet_duplicate(source, target, hand))):
                counts["skipped"] += 1
                continue
            if before_model is None and (hand['sb'],hand['bb'],hand['mode'])==GAME:
                before_model = snapshot(target)
            target.execute("""
                INSERT INTO sources(locator,sha256,adapter,platform,imported_utc)
                VALUES(?,?,'verified_replay_auto','wepoker',?) ON CONFLICT DO NOTHING
                """, (origin["locator"], origin["sha256"], utc_now()))
            source_id = target.execute("""
                SELECT id FROM sources WHERE locator=? AND sha256=? AND platform='wepoker'
                """, (origin["locator"], origin["sha256"])).fetchone()[0]
            values = dict(hand)
            del values["id"]
            values["source_id"] = source_id
            columns = ",".join(values)
            markers = ",".join("?" for _ in values)
            new_id = target.execute(f"INSERT INTO hands ({columns}) VALUES ({markers})",
                                    tuple(values.values())).lastrowid

            assigned = set()

            def resolve_roster(row):
                from ..offline_review.roster262 import usable
                name = row["observed_name"]
                player = resolve(target, "wepoker", name, suggest=False)["player_id"]
                if player is None:
                    if not usable(name):
                        raise ValueError("座位昵称缺失或无效，不能建立玩家档案")
                    player = ensure_player(target, "wepoker", name)
                if player in assigned:
                    raise ValueError("同一玩家重复入座，不能入库")
                row["player_id"] = player
                assigned.add(player)

            _copy_rows(source, target, "roster", old_id, new_id, resolve_roster)
            _copy_rows(source, target, "events", old_id, new_id)
            _copy_rows(source, target, "preflop_opportunities", old_id, new_id)
            if source.execute("SELECT 1 FROM sqlite_schema WHERE name='opponent_reveals'").fetchone():
                _copy_rows(source, target, "opponent_reveals", old_id, new_id)
            audit_event(target, "verified_replay_auto_import",
                        {"archive_hand": old_id, "source_sha256": origin["sha256"]},
                        hand_id=new_id, source_id=source_id, external_key=hand["external_key"])
            counts["inserted"] += 1
        if before_model is not None:
            refresh(target,before_model)
    return counts
