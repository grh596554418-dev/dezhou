from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import json
import unittest
from unittest.mock import patch

from poker_ai_pro.history.store import connect, transaction
from poker_ai_pro.audit import hash_file
from poker_ai_pro.offline_review.archive_queue import ArchiveQueue
from poker_ai_pro.observation import Field, Observation
from poker_ai_pro.replay_archive import ReplayArchive
from poker_ai_pro.state import StateTracker, TableState


class ReplayArchiveTests(unittest.TestCase):
    def test_receipt_needs_distinct_frames_and_pending_identity_never_counts(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root/"video.mp4"
            video.write_bytes(b"receipt fixture")
            db = root/"replay.sqlite"
            archive = ReplayArchive(db, video)
            manifest = Path(__file__).resolve().parents[1]/"poker_ai_pro_reports/history_232726_review.json"
            hand = json.loads(manifest.read_text(encoding="utf-8"))["hands"][0]

            def capture(index, terminal=False):
                fields = {"table_id": Field("736301", .9), "dealer": Field(hand["button"], .9),
                          "hand.settlement_banner": Field(terminal, .9)}
                if terminal:
                    nets = tuple(hand["net"] if seat == hand["winner"] else None for seat in range(1, 10))
                    fields["hand.winner_nets"] = Field(nets, .9)
                frame = Observation(str(index), "source", index, "h5", fields)
                state = TableState(1, "ok", table_id="736301", hand_id="hand", street="preflop",
                                   dealer=hand["button"], visible_cards=(), pot=hand["pot"])
                archive.capture(index, frame, state)

            with patch("poker_ai_pro.replay_archive.settlement_candidates", return_value=[hand]):
                capture(20)
                capture(90, True)
                capture(91, True)
                capture(91, True)
                self.assertFalse(archive.events)
                capture(92, True)
            self.assertEqual(archive.events[0]["status"], "pending")
            with closing(connect(db, read_only=True)) as reader:
                saved, = reader.execute("SELECT raw_json,settlement_json FROM hands").fetchall()
                self.assertEqual(json.loads(saved["settlement_json"])["payout"], 163)
                self.assertEqual(json.loads(saved["raw_json"])["receipt_frames"], [91, 92])
                self.assertEqual(reader.execute("SELECT COUNT(*) FROM preflop_opportunities").fetchone()[0], 0)

    def test_pending_same_id_becomes_eligible_only_after_valid_completion(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)/"20261201_232726"
            root.mkdir()
            video = root/"video.mp4"
            video.write_bytes(b"fixture")
            db = root/"replay.sqlite"
            manifest = Path(__file__).resolve().parents[1]/"poker_ai_pro_reports/history_232726_review.json"
            archive = ReplayArchive(db, video)
            for index, street, board, pot in (
                (1005, "preflop", (), 36), (1130, "flop", ("Jc", "2s", "Ac"), 57),
                (1186, "turn", ("Jc", "2s", "Ac", "3d"), 117),
                (1295, "river", ("Jc", "2s", "Ac", "3d", "6c"), 273),
                (1315, "river", (), None), (1320, "river", (), None),
            ):
                fields = {"table_id": Field("736301", .9), "dealer": Field(3, .9),
                          "hand.settlement_banner": Field(index >= 1315, .9)}
                frame = Observation(str(index), "source", index, "h5", fields)
                state = TableState(1, "ok", table_id="736301", hand_id="hand", street=street,
                                   dealer=3, visible_cards=board, pot=pot)
                archive.capture(index, frame, state)
            self.assertEqual(archive.events[0]["status"], "pending")
            with closing(connect(db, read_only=True)) as reader:
                self.assertEqual(reader.execute("SELECT COUNT(*) FROM player_profiles").fetchone()[0], 0)
            verified = ReplayArchive(db, video, manifest, hash_file(video))
            self.assertEqual(verified.complete(1), "completed")
            self.assertEqual(verified.complete(1), "already_complete")
            with closing(connect(db, read_only=True)) as reader:
                self.assertEqual([tuple(row) for row in reader.execute(
                    "SELECT id,review_status FROM hands")], [(1, "verified")])
                self.assertEqual(reader.execute("SELECT COUNT(*) FROM player_profiles").fetchone()[0], 9)
                self.assertEqual(reader.execute("SELECT COUNT(*) FROM events").fetchone()[0], 22)

    def test_slow_archive_does_not_block_frame_enqueue_and_errors_are_separate(self):
        entered, release = Event(), Event()
        output = []

        class Sink:
            def capture(self, index, observation, state):
                entered.set()
                if not release.wait(3):
                    raise RuntimeError("archive was not unblocked")
                output.append(index)
                if index == 1:
                    raise ValueError("write error")

            def finish(self):
                output.append("finish")

        queue = ArchiveQueue(Sink())
        try:
            queue.capture(1, None, None)
            self.assertTrue(entered.wait(1))
            queue.capture(2, None, None)
            queue.collect()
            self.assertEqual(output, [])
        finally:
            release.set()
            queue.close()
        self.assertEqual(output, [1, 2, "finish"])
        self.assertEqual(queue.errors, ["ValueError: write error"])
    def test_departed_seat_wager_survives_unknown_display_and_replay(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root/"video.mp4"
            video.write_bytes(b"fixture")
            for _ in range(2):
                tracker = StateTracker()
                archive = ReplayArchive(root/"audit.sqlite", video)
                for index in (125, 126, 127, 128, 129):
                    before = index <= 126
                    values = {"table_id": "123456", "dealer": 1, "seat.8.occupied": before,
                              "pot.total": 159 if before else 204, "pot.collected": 27,
                              "hand.settlement_banner": index >= 128}
                    values.update({f"board.{i}": False for i in range(1, 6)})
                    for seat, amount in enumerate((51, 6, 6, 0, 6, 0, 6 if before else 51, 6, 51), 1):
                        values[f"seat.{seat}.bet"] = amount if before or not amount else None
                        values[f"seat.{seat}.bet_candidate"] = amount if seat != 8 else None
                    frame = Observation(f"frame:{index}", "clip", index*100_000_000, "h5",
                                        {key: Field(value, .99) for key, value in values.items()})
                    state = tracker.apply(frame)
                    archive.capture(index, frame, state)
                    if index == 127:
                        self.assertIsNone(frame.fields["seat.8.bet"].value)
                        self.assertEqual(state.contributions[7], 6)
                        self.assertEqual(state.absent_contributions[0].frame, "frame:126")
            with closing(connect(root/"audit.sqlite", read_only=True)) as reader:
                hand, = reader.execute("SELECT raw_json,review_status FROM hands").fetchall()
                self.assertEqual(hand["review_status"], "pending")
                raw = json.loads(hand["raw_json"])
                entry, = raw["observations"][-1]["departed_contributions"]
                self.assertEqual((entry["seat"], entry["amount"], entry["frame"]), (8, 6, "frame:126"))
                seat = reader.execute("SELECT player_id FROM roster WHERE seat=8").fetchone()
                self.assertIsNone(seat["player_id"])
                self.assertEqual(reader.execute("SELECT count(*) FROM player_profiles").fetchone()[0], 0)

    def test_two_terminal_frames_write_once_with_retrievable_evidence(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root/"video.mp4"
            video.write_bytes(b"fixture")
            db = root/"audit.sqlite"
            state = TableState(1, "ok", table_id="123456", hand_id="hand", street="preflop",
                               dealer=2, visible_cards=(), pot=37, contributions=None)
            for start, banner, expected in ((7, 8, "inserted"), (7, 8, "duplicate_skipped"),
                                            (6, 9, "duplicate_skipped"), (6, 10, "duplicate_skipped"),
                                            (9, 11, "inserted")):
                sink = ReplayArchive(db, video)
                def frame(index, terminal):
                    fields = {"table_id": Field("123456", .9), "dealer": Field(2, .9),
                              "hand.settlement_banner": Field(terminal, .9), "pot.total": Field(37, .9)}
                    return Observation(str(index), "source", index, "h5", fields)
                sink.capture(start, frame(start, False), state)
                sink.capture(banner, frame(banner, True), state)
                self.assertEqual(sink.events, [])
                sink.capture(banner+1, frame(banner+1, True), state)
                self.assertEqual(len(sink.events), 1)
                self.assertEqual(sink.events[0]["status"], "pending")
                self.assertEqual(sink.events[0]["result"], expected)
            with closing(connect(db, read_only=True)) as reader:
                records = reader.execute("SELECT raw_json,review_status FROM hands ORDER BY id").fetchall()
                self.assertEqual(len(records), 2)
                raw = json.loads(records[0][0])
                self.assertEqual(raw["evidence_frames"], [7, 8, 9])
                self.assertIn("wagers_unconfirmed_on_some_frames", raw["pending_reasons"])

    def test_archive_refuses_an_existing_history_with_sources(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root/"video.mp4"
            video.write_bytes(b"fixture")
            db = root/"history.sqlite"
            with transaction(db) as writable:
                writable.execute("INSERT INTO sources VALUES(1,'original','abc','original','wepoker','date')")
            before = db.read_bytes()
            with self.assertRaisesRegex(ValueError, "scratch"):
                ReplayArchive(db, video)
            self.assertEqual(db.read_bytes(), before)

    def test_clip_end_without_settlement_preserves_pending_evidence(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root/"video.mp4"
            video.write_bytes(b"fixture")
            sink = ReplayArchive(root/"audit.sqlite", video)
            fields = {"table_id": Field("123456", .90), "dealer": Field(2, .90)}
            observation = Observation("1", "source", 1, "h5", fields)
            state = TableState(1, "ok", table_id="123456", hand_id="hand", street="flop",
                               dealer=2, visible_cards=("3c", "4s", "7h"))
            sink.capture(1, observation, state)
            sink.finish()
            sink.finish()
            self.assertEqual(len(sink.events), 1)
            self.assertEqual(sink.events[0]["status"], "pending")
            self.assertIn("end_of_video_without_settlement", sink.events[0]["reasons"])
