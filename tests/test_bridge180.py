"""An amount needs corroboration on both sides of the obscured observation."""
from contextlib import closing
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from poker_ai_pro.history.store import connect
from poker_ai_pro.observation import Field
from poker_ai_pro.offline_review.archive82 import verified_ids
from poker_ai_pro.replay_archive import ReplayArchive
from tests.test_archive93 import sample


class Bridge180(unittest.TestCase):
    def trial(self, n=1, field="seat.9.bet", fault=None):
        with TemporaryDirectory() as tmp:
            source, db = Path(tmp,"video.mp4"),Path(tmp,"scratch.sqlite")
            source.write_bytes(b"isolated receipts")
            archive = ReplayArchive(db, source)
            frames = [1]+[2]*n+[3,4,5,6]
            for index, i in enumerate(frames,1):
                obs,state = sample(i,fault)
                obs = replace(obs,frame_id=str(index), capture_ns=obs.capture_ns+(index-i)*100_000_000)
                state = replace(state,evidence=obs.frame_id)
                if i==2:
                    obs.fields[field] = Field()
                    state = replace(state, status="amount_unconfirmed", pot=None,contributions=None)
                    if fault=="candidate":
                        obs.fields[field+"_candidate"] = Field(21,.8)
                    if fault=="erased":
                        obs.fields["seat.8.bet"] = Field()
                    if fault=="conflict":
                        obs.fields[field] = Field(reason="digit_conflict")
                    if fault=="weak":
                        obs.fields[field] = Field(11,.55)
                    if fault=="crossed":
                        state = replace(state,money_conflict="unbalanced")
                    if fault=="actor":
                        obs.fields["hand.action_labels"] = Field((None,)+("fold",)*7+(None,),.9)
                if fault=="transfer" and i==4:
                    obs.fields["hand.external_transfers"] = Field((21,-21),.9)
                if i==3:
                    if fault=="late":
                        obs = replace(obs,capture_ns=1_001_000_000)
                    if fault=="anchor":
                        obs.fields["seat.9.stack"] = Field(84,.9)
                        state = replace(state,stacks=state.stacks[:8]+(84,))
                    if fault=="unread":
                        obs.fields[field] = Field()
                        state = replace(state,status="amount_unconfirmed",pot=None,contributions=None)
                archive.capture(index, obs, state)
            archive.finish()
            with closing(connect(db,read_only=True)) as c:
                row, = c.execute("SELECT review_status,raw_json FROM hands")
                act = [tuple(e) for e in c.execute(
                    "SELECT kind,amount,provenance FROM events WHERE roster_ordinal=9 ORDER BY seq")]
            return row["review_status"],json.loads(row["raw_json"]),act,verified_ids(archive,len(frames)+1)

    def test_raise_hidden_one_or_two_frames(self):
        for n in (1,2):
            with self.subTest(n=n):
                status,raw,events,ids=self.trial(n)
                self.assertEqual((status,ids),("verified",[1]))
                self.assertEqual(events,[("raise",18,"inferred"),("refund",12,"inferred")])
                self.assertEqual(raw["proof93"]["rows"][1]["contributions"][-1],18)
                self.assertIsNone(raw["observations"][1]["contributions"])
                self.assertEqual(raw["evidence_frames"], list(range(1,6+n)))
                for k,p in enumerate(raw["proof93"]["bridges180"],2):
                    self.assertEqual((p["frame"],p["before"],p["after"],p["debit"],p["value"]),
                                     (k,1,n+2,18,18))
                self.assertEqual(len(raw["proof93"]["bridges180"]),n)
                self.assertIn("+bridge180",raw["observed_route"]["actions"][2]["basis"])

    def test_total_hidden(self):
        status,raw,events,ids=self.trial(field="pot.total")
        self.assertEqual((status,ids),("verified",[1]))
        self.assertEqual(raw["proof93"]["bridges180"][0]["value"],54)
        self.assertIsNone(raw["observations"][1]["pot_display_candidate"])

    def test_only_unambiguous_evidence(self):
        for fault in ("source","clock","receipt","receipt_gap","stack","coverage","pot","undealt",
                      "missing_fold","identity","candidate","erased","conflict","weak","crossed",
                      "actor","late","anchor","unread","transfer"):
            with self.subTest(fault=fault):
                status,raw,events,ids=self.trial(fault=fault)
                self.assertEqual((status,ids),("pending",[]))
        self.assertEqual(self.trial(n=3)[0],"pending")
        self.assertEqual(self.trial(field="seat.2.bet")[0],"pending")
