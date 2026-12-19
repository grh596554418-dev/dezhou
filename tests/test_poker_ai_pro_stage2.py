from contextlib import closing
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from poker_ai_pro.audit import hash_file
from poker_ai_pro.history.legacy import import_legacy
from poker_ai_pro.history.store import (confirm_alias, confirm_distinct_player, connect, resolve,
                                        review_duplicate, review_hand, schema_version, transaction)


class StageTwoTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix="poker-pro-history-test-")
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.destination = self.root / "history.sqlite"

    def legacy(self, name="source.sqlite", *, normalized=True, key="h1", squid=1, names=("Alice", "Bob")):
        path = self.root / name
        identity = "player_id INTEGER" if normalized else "player_name TEXT"
        order = "record_order" if normalized else "action_id"
        with closing(sqlite3.connect(path)) as db, db:
            db.executescript(f"""
                CREATE TABLE hands(hand_id TEXT PRIMARY KEY, source TEXT, table_blinds TEXT, room TEXT,
                                   start_time TEXT, board TEXT, board_reliability TEXT, squid_game INTEGER, notes TEXT);
                CREATE TABLE hand_players(hand_id TEXT,{identity},position TEXT,hole_cards TEXT);
                CREATE TABLE actions(hand_id TEXT,{order} INTEGER,{identity},street TEXT,action TEXT,
                                     amount INTEGER,is_inferred INTEGER);
            """)
            if normalized:
                db.executescript("CREATE TABLE players(player_id INTEGER,display_name TEXT);"
                                 "CREATE TABLE player_aliases(alias TEXT,player_id INTEGER);")
                db.executemany("INSERT INTO players VALUES(?,?)", enumerate(names, 1))
                identities = (1, 2)
            else:
                identities = names
            db.execute("INSERT INTO hands VALUES(?,?,?,?,?,?,?,?,?)",
                       (key, "fixture", "3/6", "room-a", "2026-12-01T18:01:00", "2c,4c,6d",
                        "verified", squid, "rake and side pot unverified"))
            db.executemany("INSERT INTO hand_players VALUES(?,?,?,?)",
                           [(key, identities[0], None, "As,Kd"), (key, identities[1], "BB", None)])
            actions = [(identities[0], "blind", 3), (identities[1], "blind", 6),
                       (identities[0], "raise", 18), (identities[1], "call", 12)]
            db.executemany("INSERT INTO actions VALUES(?,?,?,?,?,?,0)",
                           ((key, i, actor, "preflop", verb, amount)
                            for i, (actor, verb, amount) in enumerate(actions, 1)))
        return path

    def read(self):
        return closing(connect(self.destination, read_only=True))

    def test_migration_from_empty_and_v1_with_data(self):
        with transaction(self.destination, target=1) as db:
            self.assertEqual(schema_version(db), 1)
            db.execute("INSERT INTO sources VALUES(1,'old','hash','fixture','wepoker','time')")
            db.execute("""INSERT INTO hands(id,source_id,external_key,content_hash,sb,bb,mode,raw_json)
                          VALUES(1,1,'hand','hash',3,6,'standard','{}')""")
            db.executemany("INSERT INTO players(id,platform,canonical_name) VALUES(?,'wepoker',?)",
                           [(1, "Ana"), (2, "Ben")])
            db.executemany("INSERT INTO roster(hand_id,ordinal,player_id,observed_name) VALUES(1,?,?,?)",
                           [(1, 1, "Ana"), (2, 2, "Ben")])
            db.executemany("""INSERT INTO events(hand_id,seq,roster_ordinal,street,kind,raw_amount,raw_json,provenance)
                              VALUES(1,?,?,'preflop',?,?,'{}','imported')""",
                           [(1, 1, "blind", "3"), (2, 2, "blind", "6"), (3, 1, "fold", "0")])
        with transaction(self.destination) as db:
            self.assertEqual(schema_version(db), 4)
            self.assertEqual(db.execute("SELECT review_status FROM hands").fetchone()[0], "pending")
            self.assertEqual(db.execute("SELECT COUNT(*) FROM preflop_opportunities").fetchone()[0], 1)
            review_hand(db, 1, "verified", "source checked")
            self.assertEqual(tuple(db.execute("SELECT canonical_name,pfr_opportunities FROM player_profiles").fetchone()),
                             ("Ana", 1))
        with transaction(self.destination) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM hands").fetchone()[0], 1)

    def test_refuse_legacy_destination_and_source_overwrite(self):
        source = self.legacy()
        before = hash_file(source)
        with self.assertRaises(ValueError):
            import_legacy(source, source)
        with self.assertRaises(ValueError), transaction(source):
            pass
        self.assertEqual(hash_file(source), before)

    def test_dry_run_for_missing_and_existing_target(self):
        source = self.legacy()
        result = import_legacy(self.destination, source, dry_run=True)
        self.assertEqual(result["inserted"], 1)
        self.assertFalse(self.destination.exists())
        with transaction(self.destination):
            pass
        before = hash_file(self.destination)
        import_legacy(self.destination, source, dry_run=True)
        self.assertEqual(hash_file(self.destination), before)
        with self.read() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM hands").fetchone()[0], 0)

    def test_reimport_and_provenance_preserve_unknowns(self):
        source = self.legacy()
        before = hash_file(source)
        self.assertTrue(import_legacy(self.destination, source)["bytes_unchanged"])
        self.assertEqual(import_legacy(self.destination, source)["skipped"], 1)
        self.assertEqual(hash_file(source), before)
        with self.read() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM sources").fetchone()[0], 1)
            hand = db.execute("SELECT * FROM hands").fetchone()
            for field in ("started_utc", "button_seat", "settlement_json"):
                self.assertIsNone(hand[field])
            self.assertEqual(hand["timestamp_basis"], "unknown")
            self.assertEqual(json.loads(hand["raw_json"])["hand"]["start_time"], "2026-12-01T18:01:00")
            self.assertTrue(all(row[0] is None for row in db.execute("SELECT seat FROM roster")))
            self.assertTrue(all(tuple(row) == (None, None) for row in db.execute(
                "SELECT amount,amount_semantics FROM events")))
            self.assertEqual(db.execute("SELECT COUNT(*) FROM player_profiles").fetchone()[0], 0)

    def test_source_key_change_retains_original_and_logs_once(self):
        source = self.legacy()
        import_legacy(self.destination, source)
        with closing(sqlite3.connect(source)) as db, db:
            db.execute("UPDATE hands SET notes='updated'")
        self.assertEqual(import_legacy(self.destination, source)["conflicts"], ["h1"])
        self.assertEqual(import_legacy(self.destination, source)["conflicts"], ["h1"])
        with self.read() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM hands").fetchone()[0], 1)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM sources").fetchone()[0], 2)
            rows = db.execute("SELECT details_json FROM audits WHERE code='source_key_conflict'").fetchall()
            self.assertEqual(len(rows), 1)
            self.assertEqual(json.loads(rows[0][0])["incoming"]["hand"]["notes"], "updated")

    def test_source_change_rolls_back_all_target_writes(self):
        source = self.legacy()
        with transaction(self.destination):
            pass
        old = hash_file(self.destination)
        with patch("poker_ai_pro.history.legacy.hash_file", side_effect=("before", "after")):
            with self.assertRaisesRegex(ValueError, "rolled back"):
                import_legacy(self.destination, source)
        self.assertEqual(hash_file(self.destination), old)
        with self.read() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM sources").fetchone()[0], 0)

    def test_foreign_key_error_rolls_back_review_and_related_changes(self):
        import_legacy(self.destination, self.legacy())
        with self.assertRaises(sqlite3.IntegrityError), transaction(self.destination) as db:
            review_hand(db, 1, "verified", "checked")
            db.execute("INSERT INTO preflop_opportunities VALUES(1,99,0,0)")
        with self.read() as db:
            self.assertEqual(db.execute("SELECT review_status FROM hands").fetchone()[0], "pending")
            self.assertEqual(db.execute("PRAGMA foreign_key_check").fetchall(), [])

    def test_pending_source_does_not_double_count_and_two_verified_need_resolution(self):
        source = self.legacy()
        other = self.legacy("raw.db", normalized=False, key="other-key")
        import_legacy(self.destination, source, reviewed_evidence="screened source")
        result = import_legacy(self.destination, other)
        self.assertEqual(result["duplicate_candidates"], 1)
        with transaction(self.destination) as db:
            self.assertEqual(db.execute("SELECT COUNT(DISTINCT hand_id) FROM preflop_opportunities").fetchone()[0], 2)
            self.assertEqual(db.execute("SELECT SUM(vpip_opportunities) FROM player_profiles").fetchone()[0], 2)
            review_hand(db, 2, "verified", "surface duplicate gate")
            self.assertEqual(db.execute("SELECT COUNT(*) FROM player_profiles").fetchone()[0], 0)
            review_duplicate(db, 1, 2, "confirmed", "verified same recording", 1)
            self.assertEqual(db.execute("SELECT SUM(vpip_opportunities) FROM player_profiles").fetchone()[0], 2)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM hands").fetchone()[0], 2)

    def test_mode_grouping_and_ambiguous_all_in_exclusion(self):
        first = self.legacy()
        second = self.legacy("second.sqlite", key="h2", squid=0)
        third = self.legacy("third.sqlite", key="h3", squid=0)
        with closing(sqlite3.connect(second)) as db, db:
            db.execute("UPDATE hands SET start_time='2026-12-01T18:02:00'")
        with closing(sqlite3.connect(third)) as db, db:
            db.execute("UPDATE hands SET start_time='2026-12-01T18:03:00'")
            db.execute("UPDATE actions SET action='allin' WHERE record_order=3")
        for source in (first, second, third):
            import_legacy(self.destination, source, reviewed_evidence="validated")
        with self.read() as db:
            groups = [tuple(row) for row in db.execute(
                """SELECT mode,vpip_numerator,vpip_opportunities,pfr_numerator,pfr_opportunities
                   FROM player_profiles WHERE canonical_name='Alice' ORDER BY mode""")]
            self.assertEqual(groups, [("classic_squid", 1, 1, 1, 1), ("standard", 1, 1, 1, 1)])

    def test_alias_pending_and_confirmed_without_rewriting_observed_name(self):
        base = self.legacy()
        import_legacy(self.destination, base, reviewed_evidence="validated")
        other = self.legacy("other.sqlite", key="h2", names=("Alice1", "Bob"))
        report = import_legacy(self.destination, other)
        self.assertEqual(report["nickname_candidates"]["Alice1"], ["Alice"])
        with transaction(self.destination) as db:
            self.assertEqual(resolve(db, "wepoker", "Alice1")["status"], "ambiguous")
            self.assertIsNone(db.execute("SELECT player_id FROM roster WHERE observed_name='Alice1'").fetchone()[0])
            confirm_alias(db, "wepoker", "Alice1", "Alice", "user confirmed")
            self.assertEqual(resolve(db, "wepoker", "Alice1")["status"], "confirmed_alias")
            self.assertEqual(db.execute("SELECT observed_name FROM roster WHERE observed_name='Alice1'").fetchone()[0],
                             "Alice1")
            confirm_distinct_player(db, "other-platform", "Alice1", "separate platform identity")
            self.assertEqual(resolve(db, "other-platform", "Alice1")["status"], "exact")

    def test_alias_cannot_merge_two_people_already_seated_together(self):
        import_legacy(self.destination, self.legacy())
        with self.assertRaisesRegex(ValueError, "same hand"), transaction(self.destination) as db:
            confirm_alias(db, "wepoker", "Alice", "Bob", "bad candidate")
        with self.read() as db:
            self.assertEqual(resolve(db, "wepoker", "Alice")["status"], "exact")

    def test_cli_json_and_version_keeps_stage_one_entry(self):
        args = [sys.executable, "-m", "poker_ai_pro.history", "--db", str(self.destination)]
        run = subprocess.run(args+["init"], capture_output=True, text=True, timeout=10)
        self.assertEqual(run.returncode, 0)
        self.assertEqual(json.loads(run.stdout)["result"], 4)
        run = subprocess.run([sys.executable, "-m", "poker_ai_pro", "--version"],
                             capture_output=True, text=True, timeout=10)
        self.assertEqual(run.stdout.strip(), "0.2.0")
