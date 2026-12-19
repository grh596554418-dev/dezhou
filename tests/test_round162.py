from fractions import Fraction
from unittest import TestCase

from poker_ai_pro.round162 import Round, RULE_ID
from poker_ai_pro.g54.poker_math.squid_round import SquidRound


P = tuple(f"P{i}" for i in range(1, 13))


class Classic162(TestCase):
    def test_totals_and_zero_sum(self):
        for bb in (4, 6):
            for n in range(2, 13):
                seated = P[:9]
                r = Round(P[:n], P[:n-1], set(P[:n])-set(seated), bb)
                self.assertTrue(r.complete)
                self.assertEqual(r.loser, P[n-1])
                self.assertEqual(r.transfers[r.loser], -(n-1)*6*bb)
                self.assertEqual(sum(r.transfers.values()), 0)
                self.assertEqual(r.expected_transfers(), r.transfers)
                self.assertEqual(Round.from_dict(r.as_dict()), r)

    def test_nine_player_regression(self):
        for bb in (4, 6):
            legacy, r = SquidRound(big_blind=bb), Round(P[:9], bb=bb)
            for i in range(8):
                self.assertEqual(r.remaining, 8-i)
                rate = Fraction(1, 9-i)
                old = legacy.expected_transfers({k:rate for k in range(i+1,10)})
                new = r.expected_transfers({k:rate for k in P[i:9]})
                self.assertEqual([new[k] for k in P[:9]], list(old.values()))
                legacy = legacy.after_hand(i+1)
                r = r.after_hand([P[i]])
            self.assertEqual([r.transfers[k] for k in P[:9]], list(legacy.transfers.values()))

    def test_unbounded_unique_entries_and_return(self):
        r = Round(P[:7]).after_hand([P[0]])
        self.assertEqual(r.total, 6)
        r = r.lineup(P[:9])
        self.assertEqual(r.total, 8)
        r = r.lineup(P[1:9])
        self.assertEqual(r.total, 8)
        self.assertEqual(r.lineup(P[:9]).holders, {P[0]})
        r = r.lineup(P[1:10])
        self.assertEqual((r.total, r.remaining, r.liability_bb), (9, 8, 54))
        for i in range(1, 9):
            r = r.after_hand({P[i]})
        self.assertEqual(r.transfers[P[0]], 36)
        self.assertEqual(r.transfers[P[9]], -324)

    def test_absent_payer_before_or_after_last_award(self):
        r = Round(P[:6], P[:3])
        a = r.lineup(P[:5]).after_hand([P[3]])
        b = r.after_hand([P[3]]).lineup(P[:5])
        self.assertEqual(a,b)
        self.assertEqual(a.loser, P[5])
        self.assertEqual(a.holders, set(P[:5]))
        self.assertIsNone(r.transfers)
        self.assertFalse(r.complete)

    def test_two_missing_stalls_round_until_return(self):
        r = Round(P[:6], P[:3]).lineup(P[:4])
        self.assertTrue(r.blocked)
        r = r.after_hand([P[3]])
        self.assertEqual(r.remaining, 1)
        self.assertFalse(r.complete)
        self.assertIsNone(r.transfers)
        self.assertIsNone(r.loser)
        with self.assertRaises(ValueError):
            r.expected_transfers({P[4]:1, P[5]:0})
        self.assertEqual(r, r.lineup(P[:4]))
        self.assertEqual(r.lineup(P[:5]).loser, P[5])
        self.assertFalse(r.lineup(P[:6]).complete)

    def test_verified_pot_only(self):
        r = Round(P[:6], P[:1], P[5:6])
        self.assertEqual(r.after_hand(P[:2]), r)
        self.assertEqual(r.after_hand(P[:1]), r)
        self.assertEqual(r.after_hand(P[2:3]).holders, {P[0], P[2]})
        for winners in (None, [], [P[5]], [P[10]], [P[0], P[0]], "P1"):
            with self.assertRaises(ValueError):
                r.after_hand(winners)
        with self.assertRaises(ValueError):
            Round(P[:3], P[:2]).after_hand([P[2]])

    def test_malformed_snapshot_or_lineup(self):
        for args in ((P[:1],), (P[:10],), (P[:3],P[:3]), (P[:3],[],[P[8]]),
                     ([P[1],P[1]],), ([1,2],), (["",P[0]],), (P[:2],[],[],True)):
            with self.assertRaises(ValueError):
                Round(*args)
        r = Round(P[:8])
        with self.assertRaises(ValueError):
            r.lineup(P[:10])
        for bad in ({"rule":RULE_ID+"!"}, {"remaining":9}, {"holders":list(P[:6]), "away":[P[7]]}):
            with self.assertRaises(ValueError):
                Round.from_dict({**r.as_dict(), **bad})
