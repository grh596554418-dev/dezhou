"""Transactional history schema and human-confirmed review operations."""

from contextlib import closing, contextmanager
from datetime import datetime, timezone
from difflib import SequenceMatcher
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import unicodedata

from .projection import opportunities, store_opportunities


APPLICATION_ID = 0x50415032
SCHEMA_VERSION = 4
MIGRATIONS = Path(__file__).parent / "migrations"


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def json_text(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def digest(value):
    return sha256(json_text(value).encode("utf-8")).hexdigest()


def connect(path, *, read_only=False):
    db = sqlite3.connect(path.resolve().as_uri()+"?mode=ro", uri=True) if read_only else sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    if read_only:
        db.execute("PRAGMA query_only=ON")
    return db


def schema_version(db):
    return db.execute("PRAGMA user_version").fetchone()[0]


def assert_history(db, *, allow_empty=False):
    app = db.execute("PRAGMA application_id").fetchone()[0]
    version = schema_version(db)
    if app == APPLICATION_ID and 1 <= version <= SCHEMA_VERSION:
        return version
    tables = db.execute("SELECT 1 FROM sqlite_schema WHERE name NOT LIKE 'sqlite_%' LIMIT 1").fetchone()
    if allow_empty and not tables and app == 0 and version == 0:
        return 0
    raise ValueError(f"Not a supported Poker AI Pro history database (app={app}, schema={version}).")


def migrate(db, target=SCHEMA_VERSION):
    """Caller owns the transaction, including DDL and user_version changes."""
    version = assert_history(db, allow_empty=True)
    if not version <= target <= SCHEMA_VERSION:
        raise ValueError("Downgrades and unknown migrations are unsupported.")
    for next_version in range(version+1, target+1):
        sql = (MIGRATIONS/f"{next_version:03}.sql").read_text(encoding="utf-8")
        pending = ""
        for line in sql.splitlines(keepends=True):
            pending += line
            if sqlite3.complete_statement(pending):
                db.execute(pending)
                pending = ""
        if pending.strip():
            raise ValueError(f"Migration {next_version} has an incomplete SQL statement.")
        if next_version == 2:
            migrate_preflop(db)
            db.execute("""
                INSERT INTO duplicate_reviews(first_hand,second_hand,status,reason)
                SELECT a.id,b.id,'suspected',
                       CASE WHEN a.external_key=b.external_key THEN 'same_legacy_key'
                            ELSE 'same_room_wall_time_board_and_roster' END
                FROM hands a JOIN hands b ON a.id<b.id
                JOIN sources sa ON sa.id=a.source_id JOIN sources sb ON sb.id=b.source_id
                WHERE sa.platform=sb.platform AND sa.locator<>sb.locator
                      AND (a.external_key=b.external_key OR a.dedup_key=b.dedup_key)
            """)
        db.execute(f"PRAGMA user_version={next_version}")
    if version == 0:
        db.execute(f"PRAGMA application_id={APPLICATION_ID}")
    return schema_version(db)


def migrate_preflop(db):
    for hand in db.execute("SELECT id,sb,bb FROM hands ORDER BY id"):
        hand_id, small, big = hand
        roster = {row[0] for row in db.execute("SELECT ordinal FROM roster WHERE hand_id=?", (hand_id,))}
        events = [
            {"street": row["street"], "kind": row["kind"], "provenance": row["provenance"],
             "player": row["roster_ordinal"], "raw_amount": json.loads(row["raw_amount"])}
            for row in db.execute(
                """SELECT street,kind,provenance,roster_ordinal,COALESCE(raw_amount,'null') AS raw_amount
                   FROM events WHERE hand_id=? ORDER BY seq""", (hand_id,))
        ]
        projected, _ = opportunities(roster, events, small, big)
        store_opportunities(db, hand_id, projected)


@contextmanager
def transaction(path, *, dry_run=False, target=SCHEMA_VERSION):
    if dry_run:
        db = sqlite3.connect(":memory:")
        db.row_factory = sqlite3.Row
    else:
        db = connect(path)
    with closing(db):
        if dry_run and path.exists():
            with closing(connect(path, read_only=True)) as existing:
                assert_history(existing, allow_empty=True)
                existing.backup(db)
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("BEGIN IMMEDIATE")
        try:
            migrate(db, target)
            yield db
            if db.execute("PRAGMA foreign_key_check").fetchone() is not None:
                raise ValueError("History foreign key check failed.")
            if dry_run:
                db.rollback()
            else:
                db.commit()
        except BaseException:
            db.rollback()
            raise


def audit_event(db, code, details, *, source_id=None, hand_id=None, external_key=None):
    key = digest([source_id, hand_id, external_key, code, details])
    db.execute(
        """INSERT INTO audits(source_id,hand_id,external_key,code,event_key,details_json,created_utc)
           VALUES(?,?,?,?,?,?,?) ON CONFLICT(event_key) DO NOTHING""",
        (source_id, hand_id, external_key, code, key, json_text(details), utc_now()),
    )


def exact_player(db, platform, name):
    row = db.execute(
        "SELECT id FROM players WHERE platform=? AND canonical_name=?", (platform, name)
    ).fetchone()
    return row[0] if row is not None else None


def resolve(db, platform, name, *, suggest=True):
    target = db.execute(
        "SELECT player_id FROM aliases WHERE platform=? AND observed_name=?", (platform, name)
    ).fetchone()
    if target is not None:
        return {"status": "confirmed_alias", "player_id": target[0]}
    player = exact_player(db, platform, name)
    if player is not None:
        return {"status": "exact", "player_id": player}
    if not suggest:
        return {"status": "unknown", "player_id": None}
    observed = unicodedata.normalize("NFKC", name).casefold()
    candidates = []
    for row in db.execute("SELECT canonical_name FROM players WHERE platform=?", (platform,)):
        canonical = row[0]
        compared = unicodedata.normalize("NFKC", canonical).casefold()
        score = SequenceMatcher(None, observed, compared, autojunk=False).ratio()
        if score >= .78 and min(len(observed), len(compared)) >= 3:
            candidates.append((score, canonical))
    return {"status": "ambiguous" if candidates else "unknown", "player_id": None,
            "candidates": [value for _, value in sorted(candidates, reverse=True)[:3]]}


def ensure_player(db, platform, name):
    player = resolve(db, platform, name, suggest=False)["player_id"]
    if player is not None:
        return player
    return db.execute("INSERT INTO players(platform,canonical_name) VALUES(?,?)",
                      (platform, name)).lastrowid


def confirm_alias(db, platform, observed, canonical, evidence, *, source_id=None):
    if not all(isinstance(item, str) and item.strip() for item in (platform, observed, canonical, evidence)):
        raise ValueError("Alias confirmation requires platform, names and evidence.")
    target = exact_player(db, platform, canonical)
    if target is None or observed == canonical:
        raise ValueError("Provide an existing, different canonical name.")
    existing = db.execute("SELECT player_id FROM aliases WHERE platform=? AND observed_name=?",
                          (platform, observed)).fetchone()
    if existing is not None:
        if existing[0] != target:
            raise ValueError("Alias already points to a different player.")
        return "skipped"
    old = exact_player(db, platform, observed)
    if old is not None:
        if db.execute("""SELECT 1 FROM roster a JOIN roster b USING(hand_id)
                         WHERE a.player_id=? AND b.player_id=? LIMIT 1""", (old, target)).fetchone():
            raise ValueError("Both nicknames occur in the same hand. Review the source before merging.")
        db.execute("UPDATE roster SET player_id=? WHERE player_id=?", (target, old))
        db.execute("UPDATE aliases SET player_id=? WHERE player_id=?", (target, old))
        db.execute("DELETE FROM players WHERE id=?", (old,))
    try:
        db.execute("""UPDATE roster SET player_id=? WHERE player_id IS NULL AND observed_name=?
                      AND hand_id IN (SELECT h.id FROM hands h JOIN sources s ON s.id=h.source_id
                                      WHERE s.platform=?)""", (target, observed, platform))
    except sqlite3.IntegrityError as exc:
        raise ValueError("Both nicknames occur in the same hand. Review the source before merging.") from exc
    db.execute("INSERT INTO aliases VALUES(?,?,?,?,?)", (platform, observed, target, evidence, utc_now()))
    audit_event(db, "alias_confirmed", {"platform": platform, "alias": observed, "canonical": canonical,
                                       "evidence": evidence}, source_id=source_id)
    return "confirmed"


def confirm_distinct_player(db, platform, name, evidence):
    if not platform.strip() or not name.strip() or not evidence.strip():
        raise ValueError("Distinct player confirmation requires platform, name and evidence.")
    identity = resolve(db, platform, name, suggest=False)
    if identity["status"] == "confirmed_alias":
        raise ValueError("A confirmed alias already exists for this nickname.")
    player = ensure_player(db, platform, name)
    db.execute("""UPDATE roster SET player_id=? WHERE player_id IS NULL AND observed_name=?
                  AND hand_id IN (SELECT h.id FROM hands h JOIN sources s ON s.id=h.source_id
                                  WHERE s.platform=?)""", (player, name, platform))
    audit_event(db, "distinct_player_confirmed", {"platform": platform, "name": name, "evidence": evidence})
    return player


def review_hand(db, hand_id, status, evidence):
    if not evidence.strip() or status not in {"verified", "pending", "excluded"}:
        raise ValueError("Hand review requires a valid status and evidence.")
    if status == "verified" and db.execute("""
        SELECT 1 FROM hands WHERE id=? AND legacy_source='offline_replay'
        AND (settlement_json IS NULL OR NOT EXISTS (SELECT 1 FROM events WHERE hand_id=hands.id))
    """, (hand_id,)).fetchone():
        raise ValueError("Use complete-replay to validate and add the missing replay evidence.")
    if db.execute("UPDATE hands SET review_status=? WHERE id=?", (status, hand_id)).rowcount != 1:
        raise ValueError("Hand ID not found.")
    audit_event(db, "hand_review", {"status": status, "evidence": evidence}, hand_id=hand_id)


def review_duplicate(db, first, second, status, evidence, canonical=None):
    if not evidence.strip() or status not in {"confirmed", "distinct"}:
        raise ValueError("Duplicate review requires a valid status and evidence.")
    pair = tuple(sorted((first, second)))
    row = db.execute("SELECT status,canonical_hand FROM duplicate_reviews WHERE first_hand=? AND second_hand=?",
                     pair).fetchone()
    if row is None:
        raise ValueError("Duplicate candidate pair not found.")
    if (status == "confirmed" and canonical not in pair) or (status == "distinct" and canonical is not None):
        raise ValueError("Confirmed pairs need one canonical member. Distinct pairs have none.")
    if row["status"] != "suspected":
        if (row["status"], row["canonical_hand"]) == (status, canonical):
            return "skipped"
        raise ValueError("The pair has already been reviewed.")
    if canonical is not None:
        duplicate = second if canonical == first else first
        if db.execute("""SELECT 1 FROM duplicate_reviews WHERE status='confirmed'
                          AND ((? IN (first_hand,second_hand) AND canonical_hand<>?)
                            OR canonical_hand=?
                            OR (? IN (first_hand,second_hand) AND canonical_hand<>? AND canonical_hand<>?))""",
                      (canonical, canonical, duplicate, duplicate, duplicate, canonical)).fetchone():
            raise ValueError("Review requires a single canonical hand without a chain.")
    db.execute("UPDATE duplicate_reviews SET status=?,canonical_hand=?,evidence=? WHERE first_hand=? AND second_hand=?",
               (status, canonical, evidence, *pair))
    audit_event(db, "duplicate_review", {"pair": pair, "status": status, "canonical": canonical,
                                         "evidence": evidence}, hand_id=canonical)
    return status
