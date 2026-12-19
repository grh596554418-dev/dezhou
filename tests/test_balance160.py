"""Ledger cross-checks independent of final chip credit or caption detection."""
import unittest
from poker_ai_pro.replay_archive import opening_balance160
from poker_ai_pro.archive93 import Proof
from poker_ai_pro.observation import Observation


class Balance160(unittest.TestCase):
    def setUp(self):
        self.window = dict(start=20, observations=[
            dict(frame=i, street="preflop", board=(), pot=36, pot_display_candidate=36,
                 action_labels=(None,)*9, contributions=(3,0,0,0,0,0,0,0,6),
                 stack_candidates=(99,99,99,99,6976,99,99,99,99)) for i in (20,21)])
        self.hand = dict(winner=5, button=2, undealt=[], blinds=[3,6], ante=3, net=147)
        self.credit = dict(after=7126)

    def check(self):
        return opening_balance160(self.window, self.hand, self.credit)

    def test_credit_does_not_add_refund_twice(self):
        self.assertTrue(self.check()["matched"])
        self.credit["after"] += 108
        self.assertFalse(self.check()["matched"])

    def test_blinds(self):
        for winner, amount in ((1,252),(9,255)):
            self.hand["winner"] = winner
            self.credit["after"] = amount
            self.assertTrue(self.check()["matched"])

    def test_uncertain_snapshots_cannot_veto(self):
        for attr, value in (("stack_candidates",(None,)*9), ("pot",None),
                            ("frame",23), ("occlusion_start",18), ("contributions",None),
                            ("action_labels",("call",)*9)):
            row = self.window["observations"][1]
            self.window["observations"][1] = {**row,attr:value}
            self.assertIsNone(self.check())
            self.window["observations"][1] = row
        self.window["external_motion160"] = True
        self.assertIsNone(self.check())
        self.window.clear()
        self.assertIsNone(opening_balance160({"observations":[]},self.hand,None))

    def test_gap_frame_persisted_without_bridge(self):
        proof = Proof("video","one",("r",2))
        for i in (40,42,43):
            proof.terminal(i, Observation(str(i),"video",i*10000,"c",{}))
        self.assertEqual((proof.reason, proof.first_failure), ("capture_gap",42))
        self.assertIsNone(proof.resolve())
