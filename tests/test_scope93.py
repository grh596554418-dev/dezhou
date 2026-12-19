"""Sealed MP4 and temporary SQLite files, deterministic visual and tracker observations."""
from contextlib import closing
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from PIL import Image

from poker_ai_pro.calibration import H5_ENCODED_SIZE
from poker_ai_pro.history.store import connect, transaction
from poker_ai_pro.observation import Field
from poker_ai_pro.offline_review import live_recording as live
from poker_ai_pro.offline_review.identities import SeatIdentity
from tests.test_archive93 import sample


def trial(case):
    with TemporaryDirectory(prefix="scope93-") as temp:
        root = Path(temp)
        archive, history, pending = paths = tuple(root / (n+".sqlite") for n in ("archive", "history", "pending"))
        with transaction(history):
            pass

        def record(blue):
            recording = live.LiveRecording(root)
            try:
                for i in range(1, 7):
                    names = tuple(SeatIdentity(name=(f"next{s}" if case == "lineup" and i >= 4 and s <= 2
                                                     else f"sample{s}")) for s in range(1, 10))
                    stamp = i*100_000_000+(2_000_000_000 if case == "gap" and i >= 4 else 0)
                    if case == "masked_gap":
                        stamp = i*750_000_000
                    with Image.new("RGB", H5_ENCODED_SIZE, (i, 100, blue)) as image:
                        recording.capture(image, stamp, names)
            finally:
                recording.close()
            return recording.video

        def read(image, frame_id, source, stamp):
            i = int(frame_id.split(":")[-1])+1
            obs, _ = sample(i)
            fields = dict(obs.fields, surface=Field("table", .99))
            if case == "room" and i >= 4:
                fields["table_id"] = Field("other", .95)
            if case == "glyph" and i == 4:
                fields["identity.room_change"] = Field(True, .95)
            if case == "hidden" and i in (2, 4, 5):
                fields["table_id"] = Field()
            if case == "lobby" and i == 4:
                fields["surface"] = Field("lobby", .95)
            obscured = (case == "masked_gap" and i in (2, 3)
                        or case == "masked_beat" and i == 2 or case == "masked_receipt" and i == 5)
            return replace(obs, frame_id=frame_id, source_id=source, capture_ns=stamp, fields=fields,
                           status="table_layout_unconfirmed" if obscured else
                                  "lobby" if fields["surface"].value == "lobby" else "ok")

        def track(obs):
            _, state = sample(int(obs.frame_id.split(":")[-1])+1)
            return replace(state, evidence=obs.frame_id, table_id=obs.fields["table_id"].value)

        def sabotage(info):
            if info["stage"] == "importing" and case == "tamper":
                with transaction(archive) as db:
                    db.execute("UPDATE roster SET dealt=0 WHERE ordinal=9")

        outcomes = []
        with patch.object(live, "ReplayVision") as reader, patch.object(live, "StateTracker") as tracker:
            reader.return_value.read.side_effect = read
            tracker.return_value.apply.side_effect = track
            video = record(175)
            try:
                outcomes.append(live.archive_recording(video, *paths, progress=sabotage))
            except ValueError as error:
                if case != "tamper" or "roster" not in str(error):
                    raise
                outcomes.append(dict(rejected=True))
            if case == "duplicate":
                outcomes.append(live.archive_recording(video, *paths))
                # Replay full import using the same source but an independent pending queue.
                outcomes.append(live.archive_recording(video, archive, history, root/"other.sqlite"))
                # Same proven route and board, independently encoded source.
                outcomes.append(live.archive_recording(record(220), *paths))
        with closing(connect(archive, read_only=True)) as db:
            rows = [json.loads(row[0]) for row in db.execute("SELECT raw_json FROM hands ORDER BY id")]
        with closing(connect(history, read_only=True)) as db:
            counts = {table: db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] for table in
                      ("hands", "roster", "events", "preflop_opportunities")}
            if db.execute("PRAGMA foreign_key_check").fetchone():
                raise RuntimeError("History references lost")
        return dict(outcomes=outcomes, counts=counts, segments=[r["capture93"]["start"] for r in rows],
                    reasons=[r["pending_reasons"] for r in rows])


class Scope93(TestCase):
    def test_unchanged_table_with_missing_room_keeps_resolved_hand(self):
        q = trial("hidden")
        self.assertEqual(q["segments"], [0])
        self.assertEqual(q["counts"]["hands"], 1)
        self.assertEqual(q["counts"]["roster"], 9)
        self.assertEqual(q["counts"]["preflop_opportunities"], 0)

    def test_changed_table_lineup_or_source_gap_cannot_supply_a_receipt(self):
        for case in ("room", "glyph", "gap", "lobby", "lineup"):
            with self.subTest(case=case):
                q = trial(case)
                self.assertTrue(q["reasons"][0][0].startswith("capture93_"))
                self.assertFalse(any(q["counts"].values()))

    def test_duplicate_observations_retries_and_reencoding(self):
        q = trial("duplicate")
        self.assertEqual([row["inserted"] for row in q["outcomes"]], [1, 0, 0, 0])
        self.assertEqual(q["counts"]["hands"], 1)
        self.assertEqual(q["counts"]["roster"], 9)

    def test_masked_frames_do_not_refresh_the_anchor_or_supply_actions_or_receipts(self):
        for case in ("masked_gap", "masked_beat", "masked_receipt"):
            with self.subTest(case=case):
                q = trial(case)
                self.assertFalse(any(q["counts"].values()))
                if case == "masked_gap":
                    self.assertIn("capture93_capture_gap", q["reasons"][0])
                if case == "masked_receipt":
                    self.assertIn("capture93_receipt_obscured", q["reasons"][0])

    def test_changed_verified_roster_fails_the_import_transaction(self):
        q = trial("tamper")
        self.assertTrue(q["outcomes"][0]["rejected"])
        self.assertFalse(any(q["counts"].values()))
