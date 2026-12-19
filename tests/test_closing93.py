"""Independent chip, action-order, receipt and roster gates on a street boundary."""
from contextlib import closing
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from poker_ai_pro.closing93 import close_streets
from poker_ai_pro.history.store import connect
from poker_ai_pro.observation import Field, Observation
from poker_ai_pro.offline_review.archive82 import verified_ids
from poker_ai_pro.replay_actions import observed_route
from poker_ai_pro.replay_archive import ReplayArchive
from poker_ai_pro.replay_settlement import settlement_candidates, visible_receipt
from poker_ai_pro.state import TableState


DEALT = tuple(range(1, 10))
BOARD = ("3s", "Kh", "Jd")


def sample(*, raised=True, unit=3):
    # BTN 3. Seats 9 through 3 fold one by one. SB 2 raises to 4 units
    # or completes. The BB's last call/check is not sampled before the flop.
    rows = []
    bets, stacks = [2*unit, unit]+[0]*7, [300]*9
    labels = [None]*9
    collected = unit*9

    def snap(street="preflop"):
        n = len(rows)
        rows.append(dict(frame=n, capture_ns=1+n*200_000_000, street=street, dealt=DEALT,
                         action_labels=tuple(labels), stack_candidates=tuple(stacks),
                         board=() if street == "preflop" else BOARD, contributions=tuple(bets),
                         pot=collected+sum(bets), pot_display_candidate=collected+sum(bets),
                         collected=collected, showdown_seats=None))

    snap()
    for seat in range(9, 2, -1):
        labels[seat-1] = "fold"
        snap()
    labels[1] = "raise" if raised else "call"
    bets[1] = (4 if raised else 2)*unit
    stacks[1] -= bets[1]-unit
    snap()
    collected += 2*bets[1]
    stacks[0] -= bets[1]-bets[0]
    labels[1] = None
    bets = [0]*9
    snap("flop")
    labels[1] = "bet"
    bets[1] = 4*unit
    stacks[1] -= bets[1]
    snap("flop")
    labels[0] = "fold"
    snap("flop")
    return rows


def window(rows):
    return dict(observations=rows, table=("332211", 3), street_order=["preflop", "flop"])


def resolve(rows, unit=3):
    original = observed_route(rows, 3)
    return close_streets(rows, original, DEALT, 3, unit)


class Closing93(TestCase):
    def test_actual_new_street_receipt_not_a_fabricated_old_pot(self):
        for unit in (2, 3):
            for raised in (True, False):
                with self.subTest(unit=unit, raised=raised):
                    rows = sample(unit=unit, raised=raised)
                    original = deepcopy(rows)
                    previous = observed_route(rows, 3)
                    self.assertFalse(settlement_candidates(window(rows), previous))
                    closed = close_streets(rows, previous, DEALT, 3, unit)
                    self.assertEqual(original, rows)
                    self.assertEqual(previous, observed_route(rows, 3))
                    self.assertIs(close_streets(rows, closed, DEALT, 3, unit), closed)
                    event = closed["actions"][-3]
                    self.assertEqual((event["street"], event["kind"], event["amount"]),
                                     ("preflop", "call" if raised else "check", 2*unit if raised else 0))
                    self.assertEqual((event["prior_money_frame"], event["money_frame"]), (8, 9))
                    self.assertEqual(event["pot_before"], rows[8]["pot"])
                    self.assertEqual(event["collected_after"], rows[9]["collected"])
                    candidates = settlement_candidates(window(rows), closed)
                    self.assertTrue(candidates)
                    self.assertEqual({h["pot"] for h in candidates}, {(17 if raised else 13)*unit})
                    self.assertEqual({h["refund"] for h in candidates}, {4*unit})
                    if unit == 3:
                        hand, = candidates
                        self.assertEqual(hand["winner"], 2)
                        self.assertEqual(hand["collection_evidence93"][0]["index"], 11)

    def test_multiple_streets_each_require_their_own_balanced_evidence(self):
        rows = sample()[:-1]
        opening = dict(rows[9], street="turn", board=BOARD+("Ac",), collected=75,
                       pot=75, pot_display_candidate=75, stack_candidates=(282,279)+(300,)*7)
        bet = dict(opening, action_labels=rows[10]["action_labels"], contributions=rows[10]["contributions"],
                   pot=87, pot_display_candidate=87, stack_candidates=(282,267)+(300,)*7)
        fold = dict(bet, action_labels=("fold",)+bet["action_labels"][1:])
        for row in (opening, bet, fold):
            n = len(rows)
            rows.append(dict(row, frame=n, capture_ns=1+n*200_000_000))
        route = resolve(rows)
        extended = dict(window(rows), street_order=["preflop", "flop", "turn"])
        hand, = settlement_candidates(extended, route)
        self.assertEqual((hand["winner"], hand["pot"], hand["refund"]), (2,75,12))
        self.assertEqual([(e["prior_money_frame"], e["money_frame"], e["amount"])
                          for e in hand["collection_evidence93"]], [(8,9,6), (10,11,12)])
        rows[-1]["stack_candidates"] = (282,266)+(300,)*7
        self.assertFalse(settlement_candidates(extended, route))

    def test_conflict_gap_and_ambiguous_order_preserve_original(self):
        for key, value in [("frame", 10), ("capture_ns", 1_600_000_001), ("capture_ns", 3_600_000_001),
                           ("collected", 50), ("pot", 50), ("pot_display_candidate", 52),
                           ("action_labels", ("fold",)+(None,)*8), ("contributions", (6,)+(0,)*8),
                           ("stack_candidates", (300,291)+(300,)*7),
                           ("stack_candidates", (294,290)+(300,)*7),
                           ("stack_candidates", (294,None)+(300,)*7), ("dealt", DEALT[:-1]),
                           ("board", ()), ("gap", True), ("occlusion_start", 8)]:
            with self.subTest(key=key, value=value):
                rows = sample()
                previous = observed_route(rows, 3)
                rows[9][key] = value
                self.assertIs(close_streets(rows, previous, DEALT, 3, 3), previous)
        rows = sample()
        route = observed_route(rows, 3)
        for bad in (dict(route, unordered_frames=[8]), dict(route, actions=route["actions"][:3])):
            self.assertIs(close_streets(rows, bad, DEALT, 3, 3), bad)

    def test_late_tamper_or_wrong_receipt_does_not_validate(self):
        rows = sample()
        route = resolve(rows)
        candidates = settlement_candidates(window(rows), route)
        self.assertEqual(visible_receipt(window(rows), candidates, 12, (None,34)+(None,)*7,
                                         (None,341)+(None,)*7), (None,None))
        self.assertEqual(visible_receipt(window(rows), candidates, 12, (None,35)+(None,)*7,
                                         (None,342)+(None,)*7), (None,None))
        tamper = deepcopy(route)
        tamper["actions"][-3]["collected_after"] += 1
        self.assertFalse(settlement_candidates(window(rows), tamper))
        rows[9]["stack_candidates"] = (293,291)+(300,)*7
        self.assertFalse(settlement_candidates(window(rows), route))


def replay(directory, *, registered=True, receipt=True, corrupt=False):
    """Run the real archive, database writes and review gates on synthetic OCR evidence."""
    db = directory/"archive.sqlite"
    video = directory/"source.bin"
    video.write_bytes(b"synthetic archive evidence 93")
    archive = ReplayArchive(db, video)
    frames = sample()
    if corrupt:
        frames[9]["stack_candidates"] = (293,291)+(300,)*7
    names = tuple(f"TestSeat{s}" for s in DEALT) if registered else (None,)*9
    for i in range(len(frames)+3):
        r = frames[min(i, len(frames)-1)]
        banner = i >= len(frames)
        readings = {"table_id": "332211", "dealer": 3, "hand.settlement_banner": banner,
                    "squid.seat.7": "present", "hand.action_labels": r["action_labels"],
                    "pot.total": r["pot"], "pot.collected": r["collected"]}
        if banner:
            readings["hand.winner_nets"] = (None, 35 if receipt else 34)+(None,)*7
        for s in DEALT:
            stack = 341 if banner and s == 2 else r["stack_candidates"][s-1]
            readings[f"seat.{s}.bet"] = r["contributions"][s-1]
            readings[f"seat.{s}.stack"] = readings[f"seat.{s}.stack_candidate"] = stack
        obs = Observation(f"h:{i}", "h", 1+i*200_000_000, "h5",
                          {k: Field(v,.95) for k,v in readings.items()})
        state = TableState(i, "ok", evidence=obs.frame_id, table_id="332211", hand_id="h:1",
                           street=r["street"], dealer=3, visible_cards=r["board"], pot=r["pot"],
                           contributions=r["contributions"], seats=(True,)*9,
                           stacks=r["stack_candidates"], names=names)
        archive.capture(i, obs, state)
    archive.finish()
    with closing(connect(db, read_only=True)) as conn:
        status, raw = conn.execute("SELECT review_status,raw_json FROM hands").fetchone()
        profiles = conn.execute("SELECT COUNT(*) FROM player_profiles").fetchone()[0]
        inferred = conn.execute("SELECT COUNT(*) FROM events WHERE kind='call' AND provenance='inferred'").fetchone()[0]
    return status, json.loads(raw), profiles, inferred, verified_ids(archive, len(frames)+3)


class ReplayClosing93(TestCase):
    def test_unique_credit_and_known_roster_required(self):
        for option in (None, "identity", "receipt", "wrong_debit"):
            with self.subTest(option=option), TemporaryDirectory() as tmp:
                status, raw, profiles, inferred, ids = replay(Path(tmp), registered=option != "identity",
                                                  receipt=option != "receipt", corrupt=option == "wrong_debit")
                self.assertEqual(status, "verified" if option is None else "pending")
                # An inferred preflop action cannot inflate observed opponent statistics.
                self.assertEqual(profiles, 0)
                self.assertEqual(ids, [1] if option is None else [])
                if option is None:
                    self.assertEqual(inferred, 1)
                    self.assertEqual(raw["proof93"]["closing_frames"], [9])
                    self.assertEqual(raw["receipt_frames"], [13, 14])
                    self.assertEqual(raw["observed_route"]["actions"][-3]["basis"], "collection_call93")
                    self.assertEqual(raw["observations"][8]["pot"], 45)
                    self.assertEqual(raw["observations"][9]["pot"], 51)
