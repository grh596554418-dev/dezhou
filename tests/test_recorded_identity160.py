"""Recorded compact games cannot silently create names from raw OCR."""
import json
import unittest
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from poker_ai_pro.history.store import connect
from poker_ai_pro.observation import Field
from poker_ai_pro.offline_review.identities import SeatIdentity
from poker_ai_pro.replay_archive import ReplayArchive
from tests.test_archive93 import sample


class RecordedIdentity160(unittest.TestCase):
    def exercise(self, manual=False, unknown=9):
        with TemporaryDirectory() as tmp:
            video, db = Path(tmp, "video.mp4"), Path(tmp, "scratch.sqlite")
            video.write_bytes(b"temporary archive evidence")
            archive = ReplayArchive(db, video)
            archive.canonical_names = {f"sample{s}":f"canonical{s}" for s in range(1,10) if s != unknown}
            for index in range(1,7):
                obs, state = sample(index)
                fields = {**obs.fields, "layout.table_variant":Field("compact", .95)}
                obs = replace(obs, frame_id=f"live:{index}", source_id=str(video), fields=fields)
                state = replace(state, evidence=obs.frame_id)
                names = [SeatIdentity(name=f"sample{s}", manual=manual and index == 2 and s == unknown)
                         for s in range(1,10)]
                archive.capture(index, obs, state, identities=names)
            archive.finish()
            with closing(connect(db, read_only=True)) as c:
                row, = c.execute("SELECT review_status, raw_json FROM hands").fetchall()
                return row[0],json.loads(row[1])

    def test_new_ocr_winner_and_other_unknown_seats_block_promotion(self):
        for seat in (9,4):
            status,raw = self.exercise(unknown=seat)
            self.assertEqual(status, "pending")
            self.assertEqual(raw["unconfirmed_seats160"], [seat])
            self.assertIn("unconfirmed_recorded_identity160", raw["pending_reasons"])

    def test_manual_same_name_and_known_aliases(self):
        status,raw = self.exercise(manual=True)
        self.assertEqual(status,"verified", raw.get("pending_reasons"))
        self.assertEqual(raw["manual160"]["9"]["frame"],2)
        self.assertEqual(self.exercise(unknown=None)[0],"verified")

    def test_wrong_seat_wrong_name_and_other_hand_ignored(self):
        arch = ReplayArchive.__new__(ReplayArchive)
        arch.canonical_names = {"known":"known"}
        hand = dict(undealt=list(range(3,10)))
        for seat,name,frame in ((2,"abc",3),(1,"abC",3),(1,"abc",1),(1,"abc",6)):
            window = dict(start=2,terminal_frames=[6,7],manual160={seat:dict(name=name,frame=frame)})
            self.assertEqual(arch.unconfirmed160(window,hand,{1:"abc",2:"known"}),[1])

