"""Independent all-in / delayed side-pot evidence, without hand identifiers or films."""
from copy import deepcopy
from unittest import TestCase

import cv2
import numpy as np

from poker_ai_pro import h5_831 as h5
from poker_ai_pro.offline_review import runout266 as runout


class MissingRank(TestCase):
    """Only a clear compact six can pass this fallback. An undecided other rank
    must remain unread, even when the final hand ledger would still balance.
    """
    @staticmethod
    def screen(glyph, width=14, height=22, suit=True):
        image = np.zeros((490,500,3), np.uint8)
        x = h5.BOARD_X[1]
        card = image[408:470, x:x+43]
        card[:] = 255
        if suit:
            card[34:55,9:31] = 0
        rank = cv2.resize(glyph,(width,height),interpolation=cv2.INTER_AREA)
        card[5:5+height,5:5+width] = 255-rank[:,:,None]
        return image

    def test_clear_lower_counter_and_suit_required(self):
        glyph = next(v for k,v in h5.templates().items() if k.startswith("hero_6_"))
        self.assertEqual(runout._lower_loop(self.screen(glyph), 1), "6s")
        self.assertIsNone(runout._lower_loop(self.screen(glyph, suit=False), 1))
        self.assertIsNone(runout._lower_loop(self.screen(glyph[::-1,::-1]), 1))
        broken = glyph.copy()
        broken[12:17,:] = 0
        self.assertIsNone(runout._lower_loop(self.screen(broken), 1))

    def test_no_other_rank_can_be_promoted_to_six(self):
        ranks = set()
        for key,glyph in h5.templates().items():
            if not key.startswith(("rank_", "hero_")):
                continue
            rank = key.split("_")[1]
            if rank == "6":
                continue
            ranks.add(rank)
            for size in [(12,20), (14,22), (16,24)]:
                with self.subTest(template=key, size=size):
                    self.assertIsNone(runout._lower_loop(self.screen(glyph,*size), 1))
        self.assertEqual(ranks, set("2345789TJQKA"))


class AllInDebit(TestCase):
    def setUp(self):
        self.rows = [dict(frame=i, street="turn", pot=40 + n,
                          contributions=[0, n] + [0]*7,
                          stack_candidates=[99, stack] + [70]*7)
                     for i, (n,stack) in enumerate([(0,50),(50,None),(50,0),(50,0)])]

    def test_bet_needs_sole_debit_and_two_zeros(self):
        events = []
        before = deepcopy(self.rows)
        event = runout._allin(self.rows, events)
        self.assertEqual(self.rows, before)
        self.assertEqual(events, [event])
        self.assertEqual((event["kind"], event["seat"], event["amount"]), ("bet", 2, 50))
        self.assertEqual(event["zero_frames"], [2,3])

    def test_single_frame_wrong_pot_or_other_debit_rejected(self):
        for defect in ("single", "pot", "other", "duplicate"):
            with self.subTest(defect=defect):
                rows = deepcopy(self.rows)
                if defect == "single":
                    rows.pop()
                if defect == "pot":
                    rows[1]["pot"] += 1
                if defect == "other":
                    rows[1]["contributions"][3] = 1
                if defect == "duplicate":
                    rows[-1]["frame"] = rows[-2]["frame"]
                with self.assertRaises(ValueError):
                    runout._allin(rows, [])

    def test_short_call_uses_debit_not_street_total(self):
        for row in self.rows:
            row["contributions"][0] = 80
            row["contributions"][1] += 5
            row["pot"] += 85
        event = dict(kind="call", seat=2, amount=50, frame=1, money_frame=1, prior_money_frame=0,
                     street="turn", basis="sole_allin_debit262")
        self.assertEqual(runout._allin(self.rows, [event])["amount"], 50)
        event["amount"] = 55
        with self.assertRaises(ValueError):
            runout._allin(self.rows, [event])


class SidePotRunout(TestCase):
    def setUp(self):
        self.samples = []
        def shot(count, a, b, ca=None, cb=None):
            self.samples.append(dict(frame=len(self.samples), stack_candidates=[a,b,0]+[10]*6,
                                     pot=450-a-b, action_labels=[ca,cb]+[None]*7,
                                     board=["3h","4c","As","Qh","Ts"][:count]+[False]*(5-count)))
        shot(0, 200, 150)
        shot(3, 200, 150)
        shot(3, 180, 150, "bet")
        shot(3, 180, 150, "bet")
        shot(3, 180, 150, "bet", "call")
        shot(3, 180, 130)
        shot(3, 180, 130)
        shot(4, 180, 130, "check")
        shot(4, 180, 130, "check")
        shot(4, 180, 80, None, "bet")
        shot(4, 180, 80, None, "bet")
        shot(4, 180, 80, "fold", "bet")
        shot(4, 180, 80, "fold")
        shot(5, 180, 80)
        shot(5, 180, 80)

    def test_stable_debit_after_caption(self):
        events = []
        rows = runout._tail(self.samples, events, [1,2,3])
        self.assertEqual(rows[-1]["street"], "river")
        self.assertEqual([e["amount"] for e in events], [20,20,0,50,0])
        self.assertEqual((events[1]["frame"], events[1]["money_frame"]), (4,5))
        self.assertEqual(events[-1]["kind"], "fold")

    def test_ambiguous_evidence_stays_pending(self):
        for defect in ("caption","amount","board","order","fold","unexplained"):
            with self.subTest(defect=defect):
                shots = deepcopy(self.samples)
                if defect == "caption":
                    shots[4]["action_labels"][1] = None
                if defect == "amount":
                    shots[5]["pot"] += 1
                if defect == "board":
                    shots[9]["board"][1] = "Kh"
                if defect == "order":
                    shots[7]["action_labels"][1] = "bet"
                if defect == "fold":
                    shots[11]["action_labels"][0] = shots[12]["action_labels"][0] = None
                if defect == "unexplained":
                    shots[8]["stack_candidates"][2] = 1
                with self.assertRaises(ValueError):
                    runout._tail(shots, [], [1,2,3])
