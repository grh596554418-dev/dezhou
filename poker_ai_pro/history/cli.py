"""Independent CLI for offline history import and evidence review."""

import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from ..audit import AuditError
from . import __version__
from .legacy import import_legacy
from .store import (SCHEMA_VERSION, assert_history, confirm_alias, confirm_distinct_player, connect,
                    resolve, review_duplicate, review_hand, transaction)


def emit(record):
    print(json.dumps(record, ensure_ascii=True), flush=True)


def summary(db):
    counts = ("sources", "hands", "players", "roster", "events", "aliases", "audits",
              "duplicate_reviews", "preflop_opportunities")
    return {
        "schema_version": SCHEMA_VERSION,
        "integrity_check": [row[0] for row in db.execute("PRAGMA integrity_check")],
        "foreign_key_check": [list(row) for row in db.execute("PRAGMA foreign_key_check")],
        "counts": {table: db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] for table in counts},
        "sources": [dict(row) for row in db.execute(
            "SELECT locator,sha256,platform,adapter FROM sources ORDER BY id")],
        "review": {row[0]: row[1] for row in db.execute(
            "SELECT review_status,COUNT(*) FROM hands GROUP BY review_status")},
        "duplicate_status": {row[0]: row[1] for row in db.execute(
            "SELECT status,COUNT(*) FROM duplicate_reviews GROUP BY status")},
        "audit_codes": {row[0]: row[1] for row in db.execute("SELECT code,COUNT(*) FROM audits GROUP BY code")},
        "profiles_by_game": [dict(row) for row in db.execute(
            """SELECT sb,bb,mode,COUNT(*) AS players,SUM(vpip_opportunities) AS player_opportunities
               FROM player_profiles GROUP BY sb,bb,mode ORDER BY sb,bb,mode""")],
        "profile_hands": db.execute("""
            SELECT COUNT(DISTINCT h.id) FROM profile_hands h
            JOIN preflop_opportunities o ON o.hand_id=h.id
            JOIN roster r ON r.hand_id=o.hand_id AND r.ordinal=o.roster_ordinal
            WHERE r.player_id IS NOT NULL
        """).fetchone()[0],
        "imported_settlement_status": "unverified",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m poker_ai_pro.history")
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("--db", type=Path, default=Path("poker_ai_pro_history.sqlite"),
                        help="Independent stage 2 SQLite destination.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init", help="Create or migrate the independent store.")
    transfer = commands.add_parser("import", help="Read a legacy SQLite source.")
    transfer.add_argument("source", type=Path)
    transfer.add_argument("--dry-run", action="store_true")
    transfer.add_argument("--reviewed-source", metavar="EVIDENCE",
                          help="Seed verified status for rows explicitly marked verified in a vetted source.")
    profiles = commands.add_parser("profiles", help="Show grouped VPIP/PFR numerators and opportunities.")
    profiles.add_argument("--player")
    for name, help_text in (
        ("inventory", "Count reviewed player hands, opportunities, evidence gaps and reveals."),
        ("action-profile", "Trace action statistics to reviewed hand IDs and action sequences."),
        ("showdowns", "List verified revealed cards and matching observed routes."),
    ):
        query = commands.add_parser(name, help=help_text)
        query.add_argument("--player", required=name == "action-profile")
        query.add_argument("--platform", default="wepoker")
        query.add_argument("--blinds", choices=("2/4", "3/6"))
        query.add_argument("--mode", choices=("standard", "classic_squid"))
        if name in {"action-profile", "showdowns"}:
            query.add_argument("--position")
        if name == "showdowns":
            query.add_argument("--kind", choices=("showdown", "voluntary"))
            query.add_argument("--played", action="append", default=[], metavar="STREET:ACTION")
    reveal = commands.add_parser("confirm-reveal", help="Save verified evidence of an opponent showing cards.")
    reveal.add_argument("hand_id", type=int)
    reveal.add_argument("roster_ordinal", type=int)
    reveal.add_argument("kind", choices=("showdown", "voluntary"))
    reveal.add_argument("--cards", help="Comma-separated cards, such as As,Ts. Omit for unknown cards.")
    reveal.add_argument("--frame", type=int, action="append", default=[])
    reveal.add_argument("--evidence", required=True)
    identity = commands.add_parser("resolve", help="Look up exact identity or surface candidates.")
    identity.add_argument("name")
    alias = commands.add_parser("alias", help="Confirm two names based on explicit evidence.")
    alias.add_argument("observed")
    alias.add_argument("canonical")
    alias.add_argument("--evidence", required=True)
    distinct = commands.add_parser("distinct-player", help="Confirm the nickname represents a separate player.")
    distinct.add_argument("name")
    distinct.add_argument("--evidence", required=True)
    review = commands.add_parser("review", help="Record evidence of manual hand review.")
    review.add_argument("hand_id", type=int)
    review.add_argument("status", choices=("pending", "verified", "excluded"))
    review.add_argument("--evidence", required=True)
    complete = commands.add_parser("complete-replay", help="Validate and complete a pending replay in place.")
    complete.add_argument("hand_id", type=int)
    complete.add_argument("manifest", type=Path)
    complete.add_argument("--identity-db", type=Path)
    complete.add_argument("--formal-db", type=Path, help="Import the completed hand into formal history")
    duplicate = commands.add_parser("duplicate", help="Review a suspected cross-source pair.")
    duplicate.add_argument("first", type=int)
    duplicate.add_argument("second", type=int)
    duplicate.add_argument("status", choices=("confirmed", "distinct"))
    duplicate.add_argument("--canonical", type=int)
    duplicate.add_argument("--evidence", required=True)
    commands.add_parser("summary", help="Report row counts, consistency checks and source provenance.")
    commands.add_parser("candidates", help="List cross-source duplicate candidates.")
    evidence = commands.add_parser("evidence", help="Read one hand, its raw evidence and source.")
    evidence.add_argument("hand_id", type=int)
    for command in (transfer, profiles, identity, alias, distinct):
        command.add_argument("--platform", default="wepoker")
    args = parser.parse_args(argv)
    try:
        if args.command == "complete-replay":
            from ..replay_archive import ReplayArchive
            with closing(connect(args.db, read_only=True)) as db:
                row = db.execute("""SELECT s.locator,s.sha256 FROM hands h JOIN sources s ON s.id=h.source_id
                                    WHERE h.id=? AND h.legacy_source='offline_replay'""",
                                 (args.hand_id,)).fetchone()
            if row is None:
                raise ValueError("Replay hand ID not found.")
            archive = ReplayArchive(args.db, Path(row["locator"]), args.manifest, row["sha256"], args.identity_db)
            completed = archive.complete(args.hand_id)
            result = {"status": "ok", "result": completed, "hand_id": args.hand_id}
            if args.formal_db:
                from .replay_import import import_verified
                result["formal_import"] = import_verified(archive.db,args.formal_db,[args.hand_id])
            emit(result)
            return 0
        if args.command == "import":
            report = import_legacy(args.db, args.source, args.platform, dry_run=args.dry_run,
                                   reviewed_evidence=args.reviewed_source)
            emit({"status": "conflicts" if report["conflicts"] else "ok", **report})
            return 3 if report["conflicts"] else 0
        if args.command in {"init", "alias", "distinct-player", "review", "duplicate", "confirm-reveal"}:
            with transaction(args.db) as db:
                if args.command == "alias":
                    result = confirm_alias(db, args.platform, args.observed, args.canonical, args.evidence)
                elif args.command == "distinct-player":
                    result = confirm_distinct_player(db, args.platform, args.name, args.evidence)
                elif args.command == "review":
                    review_hand(db, args.hand_id, args.status, args.evidence)
                    result = args.status
                elif args.command == "confirm-reveal":
                    from .action_profiles import record_reveal
                    result = record_reveal(db, args.hand_id, args.roster_ordinal, args.kind,
                                           args.cards, args.evidence, args.frame)
                elif args.command == "duplicate":
                    result = review_duplicate(db, args.first, args.second, args.status,
                                              args.evidence, args.canonical)
                else:
                    result = SCHEMA_VERSION
            emit({"status": "ok", "result": result})
            return 0

        if not args.db.is_file():
            raise FileNotFoundError(args.db)
        with closing(connect(args.db, read_only=True)) as db:
            if assert_history(db) != SCHEMA_VERSION:
                raise ValueError("Run history init to upgrade the store first.")
            if args.command == "summary":
                result = summary(db)
            elif args.command in {"inventory", "action-profile", "showdowns"}:
                from .action_profiles import DECISIONS, STREETS, report

                identity = resolve(db, args.platform, args.player) if args.player is not None else None
                played = [tuple(item.split(":")) for item in getattr(args, "played", ())]
                if any(len(item) != 2 or item[0] not in STREETS or item[1] not in DECISIONS for item in played):
                    raise ValueError("Each --played filter must be STREET:ACTION, such as flop:bet.")
                if identity is not None and identity["player_id"] is None:
                    rows = []
                else:
                    rows = list(report(db, args.platform, player=identity["player_id"] if identity else None,
                                       details=args.command != "inventory",
                                       position=getattr(args, "position", None), played=played,
                                       reveal_kind=getattr(args, "kind", None)))
                if args.blinds:
                    small, big = map(int, args.blinds.split("/"))
                    rows = [row for row in rows if (row["sb"], row["bb"]) == (small, big)]
                if args.mode:
                    rows = [row for row in rows if row["mode"] == args.mode]
                for row in rows:
                    if args.command == "action-profile":
                        row.pop("revealed")
                    elif args.command == "showdowns":
                        row.pop("metrics")
                result = {"identity": identity, "profiles": rows}
            elif args.command == "resolve":
                result = resolve(db, args.platform, args.name)
            elif args.command == "candidates":
                result = {"pairs": [dict(row) for row in db.execute(
                    """SELECT d.*,a.external_key AS first_key,b.external_key AS second_key
                       FROM duplicate_reviews d JOIN hands a ON a.id=d.first_hand
                       JOIN hands b ON b.id=d.second_hand ORDER BY first_hand,second_hand""")]}
            elif args.command == "evidence":
                row = db.execute(
                    """SELECT h.*,s.locator,s.sha256,s.adapter FROM hands h JOIN sources s ON s.id=h.source_id
                       WHERE h.id=?""", (args.hand_id,)
                ).fetchone()
                if row is None:
                    raise ValueError("Hand ID not found.")
                hand = dict(row)
                hand["raw"] = json.loads(hand.pop("raw_json"))
                result = {"hand": hand, "confirmed_reveals": [dict(item) for item in db.execute(
                    "SELECT * FROM opponent_reveals WHERE hand_id=? ORDER BY roster_ordinal,kind",
                    (args.hand_id,))], "audit": [dict(item) for item in db.execute(
                    """SELECT code,details_json,created_utc FROM audits WHERE hand_id=? ORDER BY id""",
                    (args.hand_id,))]}
            else:
                identity = resolve(db, args.platform, args.player) if args.player is not None else None
                rows = db.execute(
                    """SELECT * FROM player_profiles WHERE platform=? AND (? OR player_id=?)
                       ORDER BY canonical_name,sb,bb,mode""",
                    (args.platform, identity is None, identity["player_id"] if identity else None),
                )
                profiles = [dict(row) for row in rows]
                from .profiles import grouped_profiles
                conditional = {(item["player_id"], item["sb"], item["bb"], item["mode"]): item["first_raise_fold"]
                               for item in grouped_profiles(db, args.platform, identity["player_id"]
                                                           if identity else None)}
                for profile in profiles:
                    key = tuple(profile[field] for field in ("player_id", "sb", "bb", "mode"))
                    profile["first_raise_fold"] = conditional.get(
                        key, {role: {"hits": 0, "opportunities": 0, "rate": None}
                              for role in ("limper", "big_blind")})
                if identity is not None:
                    for profile in profiles:
                        profile["sources"] = [dict(row) for row in db.execute(
                            """SELECT s.locator,s.sha256,COUNT(*) AS opportunities FROM profile_hands h
                               JOIN preflop_opportunities o ON o.hand_id=h.id
                               JOIN roster r ON r.hand_id=o.hand_id AND r.ordinal=o.roster_ordinal
                               JOIN sources s ON s.id=h.source_id
                               WHERE r.player_id=? AND h.sb=? AND h.bb=? AND h.mode=?
                               GROUP BY s.id ORDER BY s.id""",
                            (profile["player_id"], profile["sb"], profile["bb"], profile["mode"]))]
                result = {"identity": identity, "profiles": profiles}
        emit({"status": "ok", "result": result})
        return 0
    except (AuditError, OSError, ValueError, KeyError, sqlite3.Error) as exc:
        emit({"status": "history_error", "message": str(exc)})
        return 2
