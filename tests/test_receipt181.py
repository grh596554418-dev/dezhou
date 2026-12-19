"""Strict conservation across the whole table. Pending hints cannot fund history."""
from contextlib import closing
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from poker_ai_pro.history.store import connect, digest
from poker_ai_pro.observation import Field
from poker_ai_pro.offline_review.archive82 import verified_ids
from poker_ai_pro.replay_archive import ReplayArchive
from tests.test_archive93 import sample


def scene(index, fault=None):
    phase = 1 if index<=2 else 2 if index<12 else 4
    obs,state = sample(phase)
    fields = obs.fields
    obs = replace(obs,frame_id=str(index),capture_ns=index*150_000_000)
    state = replace(state,evidence=obs.frame_id)
    if phase==2:
        active = [None if s<12-index else "fold" for s in range(1,9)]
        fields["hand.action_labels"] = Field((*active,"raise"),.9)
    if index>=12:
        fields.pop("hand.winner_nets")
        for i,n in enumerate((94,97,100,100,100,100,100,100,135),1):
            fields[f"seat.{i}.stack_candidate"] = Field(n,.9)
        if fault=="split":
            fields["seat.1.stack_candidate"] = Field(104,.9)
        if fault=="external":
            fields["hand.external_transfers"] = Field((-36,36),.9)
        if fault=="late" and index>=14:
            obs = replace(obs,capture_ns=obs.capture_ns+2_000_000_000)
        if fault=="short" or fault=="transient" and index==13:
            fields["seat.9.stack_candidate"] = Field(134,.9)
        if fault=="conflict":
            fields["hand.winner_nets"] = Field((None,)*8+(47,),.9)
        if fault=="missing":
            fields.pop("seat.2.stack_candidate")
    return obs,state


class WholeTable181(unittest.TestCase):
    def exercise(self, fault=None, tamper=False):
        with TemporaryDirectory() as tmp:
            source,db=Path(tmp,'video.mp4'),Path(tmp,'scratch.sqlite')
            source.write_bytes(b"bookended receipts")
            a=ReplayArchive(db,source)
            for i in range(1,15):
                a.capture(i,*scene(i,fault))
            a.finish()
            with closing(connect(db)) as con:
                row, = con.execute('SELECT * FROM hands')
                raw=json.loads(row["raw_json"])
                if tamper:
                    raw["balance181"]["pair"][0]["stacks"][1]+=1
                    con.execute("UPDATE hands SET raw_json=?,content_hash=?", (json.dumps(raw),digest(raw)))
                    con.commit()
            return row["review_status"],raw,verified_ids(a,15)

    def test_fold_collects_and_refund_is_counted_once(self):
        status,raw,ids=self.exercise()
        self.assertEqual((status,ids),("verified",[1]))
        self.assertEqual(raw["receipt_frames"],[13,14])
        self.assertEqual(raw["observed_winner_credit"]["credit"],53)
        self.assertEqual(raw["balance181"]["pair"][0]["stacks"][-1],135)

    def test_unconfirmed_balances_never_import(self):
        for fault in ("short","split","missing","conflict","external","transient","late"):
            with self.subTest(fault=fault):
                status,raw,ids=self.exercise(fault)
                self.assertEqual((status,ids),("pending",[]))
                self.assertNotIn("balance181",raw)

    def test_recheck_rereads_stacks_even_with_fresh_hash(self):
        with self.assertRaises(ValueError):
            self.exercise(tamper=True)

    def test_late_caption_stays_pending(self):
        for fault in ("clean","once","external","other_table"):
            with self.subTest(fault=fault),TemporaryDirectory() as temp:
                video,db=Path(temp,"video.mp4"),Path(temp,"scratch.sqlite")
                video.write_bytes(b"pending caption")
                a=ReplayArchive(db,video)
                for i in range(1,8):
                    o,s=sample(i,"missing_fold")
                    if 4<=i<=5 or fault=="once" and i==7:
                        o.fields.pop("hand.winner_nets")
                    if i==7 and fault=="other_table":
                        o.fields["table_id"]=Field("other",.95)
                    if i==7 and fault=="external":
                        o.fields["hand.external_transfers"]=Field((36,-36),.95)
                    a.capture(i,o,s)
                a.finish()
                with closing(connect(db,read_only=True)) as con:
                    row,=con.execute("SELECT * FROM hands")
                    raw=json.loads(row["raw_json"])
                    self.assertIsNone(row["settlement_json"])
                    self.assertEqual(row["review_status"],"pending")
                    self.assertEqual("caption181" in raw,fault=="clean")
                    if fault=="clean":
                        self.assertEqual(raw["caption181"]["frames"],[6,7])
                        self.assertEqual(raw["caption181"]["net"],32)
                        self.assertEqual(row["content_hash"],digest(raw))
                    self.assertEqual(verified_ids(a,8),[])
