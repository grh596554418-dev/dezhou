"""Searchable queue of replay hands awaiting review."""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from .store import connect, json_text


DEFAULT_PENDING = Path(__file__).resolve().parents[2] / "poker_ai_pro_pending.sqlite"
SCHEMA = """
CREATE TABLE IF NOT EXISTS pending_hands (
    archive_path TEXT NOT NULL,
    archive_hand_id INTEGER NOT NULL,
    source_path TEXT NOT NULL,
    source_sha256 TEXT NOT NULL,
    start_frame INTEGER,
    end_frame INTEGER,
    table_key TEXT,
    board TEXT,
    reasons_json TEXT NOT NULL,
    evidence_json TEXT NOT NULL,
    roster_json TEXT NOT NULL,
    events_json TEXT NOT NULL,
    PRIMARY KEY (archive_path, archive_hand_id)
);
CREATE INDEX IF NOT EXISTS pending_by_video ON pending_hands(source_sha256, start_frame);
"""


def open_queue(path):
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    db.executescript(SCHEMA)
    return db


def sync_pending(archive, destination=DEFAULT_PENDING):
    archive = archive.resolve()
    if not archive.is_file() or archive == destination.resolve():
        raise ValueError("Pending review requires a separate replay archive.")
    with closing(connect(archive, read_only=True)) as source, closing(open_queue(destination)) as queue:
        source.execute("BEGIN")
        rows = source.execute("""
            SELECT h.*,s.locator,s.sha256 FROM hands h JOIN sources s ON s.id=h.source_id
            WHERE h.review_status='pending' AND h.legacy_source='offline_replay'
            ORDER BY h.id
        """)
        count = 0
        with queue:
            queue.execute("DELETE FROM pending_hands WHERE archive_path=?", (str(archive),))
            for hand in rows:
                raw = json.loads(hand["raw_json"])
                roster = [dict(row) for row in source.execute(
                    "SELECT * FROM roster WHERE hand_id=? ORDER BY ordinal", (hand["id"],))]
                events = [dict(row) for row in source.execute(
                    "SELECT * FROM events WHERE hand_id=? ORDER BY seq", (hand["id"],))]
                queue.execute("""
                    INSERT INTO pending_hands VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
                """, (str(archive), hand["id"], hand["locator"], hand["sha256"], raw.get("start"),
                      raw.get("end_frame"), hand["table_key"], hand["board_raw"],
                      json_text(raw.get("pending_reasons", [])), hand["raw_json"],
                      json_text(roster), json_text(events)))
                count += 1
        return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sync", type=Path, help="Refresh pending hands from a replay archive")
    parser.add_argument("--hand", type=int, help="Show evidence for this replay archive hand ID")
    args = parser.parse_args()
    if args.sync:
        sync_pending(args.sync)
    with closing(open_queue(DEFAULT_PENDING)) as db:
        if args.hand is None:
            rows = db.execute("""SELECT archive_hand_id,source_path,start_frame,end_frame,reasons_json
                                 FROM pending_hands ORDER BY source_path,start_frame""")
        else:
            rows = db.execute("SELECT * FROM pending_hands WHERE archive_hand_id=?", (args.hand,))
        print(json.dumps([dict(row) for row in rows], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
