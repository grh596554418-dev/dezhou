"""Real mp4 files, independent frame clocks and three temporary SQLite databases."""
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import json
import sqlite3

from PIL import Image

from poker_ai_pro.audit import hash_file
from poker_ai_pro.calibration import H5_ENCODED_SIZE
from poker_ai_pro.history.store import connect, transaction
from poker_ai_pro.observation import Field, Observation
from poker_ai_pro.offline_review import archive82, live_recording as live
from poker_ai_pro.offline_review.identities import SeatIdentity
from poker_ai_pro.state import TableState


SEATS = [SeatIdentity(name=f"Test{i}") for i in range(1,10)]


def observe(frame,frame_id,source,timestamp):
    # Button 3, small blind 2, big blind 1. Seven players and the small
    # blind fold one by one. Big blind gets 33 plus a 3-chip refund.
    i = int(frame_id.split(":")[-1])
    labels = tuple("fold" if seat!=1 and seat>=10-i else None for seat in range(1,10))
    fields = dict(surface="table",dealer=3)
    fields.update({"hand.settlement_banner":i>=9,"squid.seat.7":"present",
                   "pot.total":36,"hand.action_labels":labels})
    if i>=9:
        fields["hand.winner_nets"] = (27,)+(None,)*8
    return Observation(frame_id,source,timestamp,"h5",
                       {k:Field(v,.99) for k,v in fields.items()})


def track(observation):
    return TableState(1,"ok",table_id=observation.fields["table_id"].value,
                      dealer=3,hand_id="verified82",street="preflop",pot=36,
                      seats=(True,)*9,visible_cards=(),contributions=(6,3)+(0,)*7)


class Recording82(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.archive,self.history,self.pending = (self.root/(name+".sqlite") for name in
                                                  ("archive","history","pending"))
        with transaction(self.history):
            pass

    def record(self,count=12):
        capture = live.LiveRecording(self.root)
        with Image.new("RGB",H5_ENCODED_SIZE,"#234561") as image:
            for index in range(count):
                capture.capture(image,10+index*350_000_000+index**2,SEATS)
        capture.close()
        capture.close()
        self.video = capture.video
        self.status = archive82.state_path(self.video)
        self.frames = self.video.with_name("frames.jsonl")

    def process(self,callback=None,reader=observe):
        with patch.object(live,"ReplayVision") as vision,patch.object(live,"StateTracker") as tracker:
            vision.return_value.read.side_effect=reader
            tracker.return_value.apply.side_effect=track
            return live.archive_recording(self.video,self.archive,self.history,self.pending,progress=callback)

    def hands(self):
        with closing(connect(self.history,read_only=True)) as db:
            return db.execute("SELECT COUNT(*) FROM hands").fetchone()[0]

    def test_complete_verified_hand_retries_then_deduplicates(self):
        self.record()
        with transaction(self.history) as db:
            db.execute("CREATE TRIGGER stop82 BEFORE INSERT ON hands BEGIN SELECT RAISE(ABORT,'retry'); END")
        with self.assertRaisesRegex(sqlite3.IntegrityError,"retry"):
            self.process()
        self.assertEqual(self.hands(),0)
        failed = json.loads(self.status.read_text("utf8"))
        self.assertEqual((failed["stage"],failed["failed_stage"]),("failed","importing"))
        with transaction(self.history) as db:
            db.execute("DROP TRIGGER stop82")
        updates=[]
        retry=self.process(updates.append)
        self.assertEqual((retry["archived"],retry["inserted"],retry["pending"]),(1,1,0))
        self.assertEqual(updates[-1]["stage"],"completed")
        self.assertEqual(updates[-1]["attempt"],2)
        self.assertNotIn("failed_stage",json.loads(self.status.read_text("utf8")))
        repeated = self.process()
        self.assertTrue(repeated["reused"])
        self.assertEqual((repeated["inserted"],repeated["skipped"],self.hands()),(0,1,1))

    def test_unconfirmed_receipt_stays_pending(self):
        self.record(11)
        result=self.process()
        self.assertEqual((result["archived"],result["inserted"],result["pending"]),(1,0,1))
        self.assertEqual(self.hands(),0)

    def test_malformed_capture_never_seals(self):
        for timestamp,names in ((50,SEATS),(49,SEATS),(True,SEATS),(52,SEATS[:-1])):
            capture=live.LiveRecording(self.root)
            with Image.new("RGB",H5_ENCODED_SIZE) as frame:
                capture.capture(frame,50,SEATS)
                with self.assertRaises(ValueError):
                    capture.capture(frame,timestamp,names)
            with self.assertRaises(ValueError):
                capture.close()
            self.video=capture.video
            with self.assertRaises(ValueError):
                self.process()
        self.assertEqual(self.hands(),0)

    def test_missing_or_swapped_evidence_blocks_even_valid_length(self):
        self.record(3)
        original=self.frames.read_bytes()
        for bad in (original+original,original.splitlines(True)[0],
                    original.replace(b"Test1",b"Test2")):
            self.frames.write_bytes(bad)
            with self.assertRaisesRegex(ValueError,"evidence"):
                self.process()
        self.frames.write_bytes(original)
        self.video.write_bytes(self.video.read_bytes()+b"changed")
        with self.assertRaisesRegex(ValueError,"Video differs"):
            self.process()
        self.assertFalse(self.archive.exists())
        self.assertEqual(self.hands(),0)

    def test_decoder_and_vision_must_match_evidence(self):
        self.record(3)
        def shifted(*args):
            row=observe(*args)
            return replace(row,capture_ns=row.capture_ns+1)
        with self.assertRaisesRegex(ValueError,"Observation"):
            self.process(reader=shifted)
        decode=live.offline_frames
        def frames(*args):
            for i,offset,frame,source,basis in decode(*args):
                yield i+1,offset,frame,source,basis
        with patch.object(live,"offline_frames",frames):
            with self.assertRaisesRegex(ValueError,"Decoded frame"):
                self.process()
        self.assertFalse(self.pending.exists())
        self.assertEqual(self.hands(),0)

    def test_internal_counts_and_timestamps_checked_independently_of_hash(self):
        self.record(4)
        original=self.frames.read_bytes().splitlines(True)
        evidence=json.loads(self.status.read_text("utf8"))
        for lines in (original[:-1],original+[original[-1]],original[:1]+[original[2],original[1],original[3]]):
            self.frames.write_bytes(b"".join(lines))
            evidence["frames_sha256"]=hash_file(self.frames)
            archive82.save(self.video,evidence)
            with self.assertRaises(ValueError):
                self.process()
        self.assertFalse(self.pending.exists())
        self.assertEqual(self.hands(),0)

    def test_legacy_recording_not_automatically_adopted(self):
        self.record(2)
        self.status.unlink()
        raw=self.video.read_bytes(),self.frames.read_bytes()
        with self.assertRaises(FileNotFoundError):
            self.process()
        self.assertFalse(self.status.exists())
        self.assertEqual((self.video.read_bytes(),self.frames.read_bytes()),raw)
        self.assertEqual(self.hands(),0)

    def test_changed_settlement_frames_block_retry(self):
        self.record()
        with patch.object(live,"sync_pending",side_effect=OSError("pending offline")):
            with self.assertRaises(OSError):
                self.process()
        with transaction(self.archive) as db:
            db.execute("""UPDATE hands SET raw_json=json_set(raw_json,'$.receipt_frames[1]',200)""")
        with self.assertRaisesRegex(ValueError,"misaligned"):
            self.process()
        self.assertEqual(self.hands(),0)
