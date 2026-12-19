"""Automatic recovery requires continuous, unambiguous, paid-and-receipted action evidence."""
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

from poker_ai_pro.history.store import connect
from poker_ai_pro.observation import Field, Observation
from poker_ai_pro.offline_review.archive82 import verified_ids
from poker_ai_pro.poker_math.settlement import capped_fee
from poker_ai_pro.replay_archive import ReplayArchive
from poker_ai_pro.state import TableState


def sample(i, fault=None):
    # Dealer 3, SB 2, BB 1. At frame 2 seat 9 raises and seats 8 through 2
    # explicitly fold. The big blind acts alone in the following frame.
    terminal = i >= 4
    bets = (6, 3, 0, 0, 0, 0, 0, 0, 18 if i>=2 else 0)
    labels = ([None]*9 if i==1 else [None if i==2 else "fold"] + ["fold"]*7 + ["raise"])
    if fault == "missing_fold" and i>=2:
        labels[4] = None
    fields = dict(table_id=Field("test", .95), dealer=Field(3, .95))
    fields["pot.total"] = Field(27+sum(bets), .9)
    fields["pot.collected"] = Field(27, .9)
    fields["hand.action_labels"] = Field(tuple(labels), .9)
    fields["hand.settlement_banner"] = Field(terminal, .9)
    fields["squid.seat.1"] = Field("present", .9)
    for s, wager in enumerate(bets, 1):
        fields[f"seat.{s}.bet"] = Field(wager, .9)
        fields[f"seat.{s}.stack"] = Field(100-wager, .9)
    if i==2:
        if fault=="stack":
            fields["seat.9.stack"] = Field(83, .95)
        if fault=="coverage":
            fields["seat.3.stack"] = Field(100, .5)
        if fault=="undealt":
            fields["seat.3.not_dealt"] = Field(True, .95)
        if fault=="pot":
            fields["pot.collected"] = Field(24, .9)
    if terminal:
        net = 33-capped_fee(42, 6, "floor")
        if fault=="receipt":
            net += 1
        fields["hand.winner_nets"] = Field((None,)*8+(net,), .95)
    stamp = i*100_000_000
    if (fault=="clock" and i>=2) or (fault=="receipt_gap" and i>=6):
        stamp += 2_000_000_000
    obs = Observation(str(i), "other" if fault=="source" and i==2 else "test", stamp, "h5", fields)
    names = tuple(f"sample{s}" if s!=5 or fault!="identity" else None for s in range(1, 10))
    state = TableState(i, "ok", str(i), table_id="test", hand_id="hand", street="preflop",
                       dealer=3, visible_cards=(), pot=27+sum(bets), seats=(True,)*9,
                       contributions=bets, stacks=tuple(100-n for n in bets), names=names)
    return obs, state


class Archive93(unittest.TestCase):
    def exercise(self, fault=None):
        with TemporaryDirectory() as tmp:
            source, db = Path(tmp, "video.mp4"), Path(tmp, "scratch.sqlite")
            source.write_bytes(b"temporary archive evidence")
            archive = ReplayArchive(db, source)
            for i in range(1, 7):
                archive.capture(i, *sample(i, fault))
            archive.finish()
            with closing(connect(db, read_only=True)) as c:
                row, = c.execute("SELECT raw_json,review_status FROM hands").fetchall()
                events = [tuple(r) for r in c.execute(
                    "SELECT roster_ordinal,kind,amount,provenance FROM events ORDER BY seq")]
                count = c.execute("SELECT COUNT(*) FROM preflop_opportunities").fetchone()[0]
            return row["review_status"], json.loads(row["raw_json"]), events, count, verified_ids(archive, 7)

    def test_same_frame_repair_with_real_receipt_writes_one_verified_ledger(self):
        status, raw, events, count, ids = self.exercise()
        self.assertEqual(status, "verified", raw.get("proof93"))
        self.assertEqual(raw["proof93"]["fast_frames"], [2])
        self.assertEqual(raw["proof93"]["dealt"], list(range(1, 10)))
        self.assertEqual(raw["receipt_frames"], [5, 6])
        self.assertEqual(raw["evidence_frames"], list(range(1, 7)))
        self.assertEqual(raw["observed_route"]["unordered_frames"], [])
        self.assertEqual(events[2], (9, "raise", 18, "inferred"))
        self.assertEqual([e[0] for e in events[3:-1]], list(range(8, 0, -1)))
        self.assertEqual(events[-1], (9, "refund", 12, "inferred"))
        self.assertEqual(ids, [1])
        # A settled hand with inferred ordering must not count as imported VPIP/PFR.
        self.assertEqual(count, 0)

    def test_no_upgrade_with_unknown_or_contradictory_evidence(self):
        for fault in ("source", "clock", "receipt_gap", "coverage", "stack", "pot", "undealt",
                      "missing_fold", "receipt", "identity"):
            with self.subTest(fault=fault):
                status, raw, _, count, ids = self.exercise(fault)
                self.assertEqual((status, count, ids), ("pending", 0, []))
                if fault in ("receipt", "identity"):
                    self.assertEqual(raw["proof93"]["status"], "resolved")
                else:
                    self.assertEqual(raw["proof93"]["status"], "blocked")


if __name__ == "__main__":
    unittest.main()
