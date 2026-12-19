from pathlib import Path
import json
from tempfile import TemporaryDirectory
from unittest import TestCase

from poker_ai_pro.ledger163 import Ledger
from poker_ai_pro.round162 import Round


def seats(ids):
    return dict(enumerate(ids,1))


class Ledger163(TestCase):
    def setUp(self):
        self.l = Ledger()
        self.start = self.l.observe("A", seats("abcdefghi"), {"a"}, 7)

    def reject(self, *args, **kwargs):
        before = self.l.as_dict()
        with self.assertRaises(ValueError):
            self.l.observe(*args, **kwargs)
        self.assertEqual(self.l.as_dict(), before)

    def test_same_hand_and_stale(self):
        self.assertIs(self.l.observe("A", seats("abcdefghi"), ["a"], 7), self.start)
        self.reject("A", seats("jbcdefghi"), [], 8)
        self.l.observe("B", seats("jbcdefghi"), [], 8)
        self.reject("A", seats("abcdefghi"), ["a"], 7)
        self.assertEqual(len(self.l.events), 2)

    def test_reuse_return_and_move(self):
        self.assertEqual(self.l.observe("B", seats("bcdefghi"), [], 7).away, {"a"})
        curr = self.l.observe("C", seats("bcdefghij"), ["b"], 7)
        self.assertEqual((curr.holders,curr.total,curr.liability_bb), ({"a","b"},9,54))
        curr = self.l.observe("D", seats("acdefghij"), ["a"], 7)
        self.assertEqual(curr.away, {"b"})
        self.assertEqual(self.l.observe("E", seats("cdefghija"), ["a"], 7), curr)
        self.assertEqual(self.l.serial, 1)
        self.assertEqual(Ledger.from_dict(self.l.as_dict()).current, curr)

    def test_contradictions_are_atomic(self):
        self.reject("B", seats("abcdefghi"), [], 8)
        self.reject("B", seats("abcdefghi"), ["a","b","c"], 5)
        self.reject("B", seats("jbcdefghi"), ["j"], 7)
        self.reject("B", seats("abcdefghi"), ["a"], 6)
        self.reject("B", seats("abcdeff"), ["a"], 7)
        self.reject("B", seats("abcdefghi"), [], 8, new_round=True)
        self.reject("B", seats("abcdefghi"), ["a"], True)
        self.reject("B", {0:"a",2:"b"}, [], 1)
        self.assertEqual(self.l.current, self.start)

    def test_new_round_no_invented_winner(self):
        old = self.l.correct("A", seats("abcdefghi"), Round(list("abcdefghi"),list("abcdefg")), "核实")
        self.l.observe("B", seats("abcdefg"), [], 6, new_round=True)
        self.assertIsNone(old.loser)
        self.assertEqual((self.l.serial, self.l.current.total), (2,6))
        self.assertFalse(self.l.current.away)

    def test_missing_two_then_one_returns(self):
        self.l.correct("A", seats("abcd"), Round(list("abcdef"), list("abcd"), list("ef")), "补离座")
        self.reject("B", seats("abcd"), [], 3, new_round=True)
        self.assertTrue(self.l.observe("B", seats("abcd"), list("abcd"), 1).blocked)
        self.assertEqual(self.l.observe("C", seats("abcde"), list("abcde"), 0).loser, "f")

    def test_automatic_forfeiture_after_main_pot(self):
        self.l.correct("A", seats("abcde"), Round(list("abcdef"), list("abc"), ["f"]), "补离座")
        r = self.l.observe("B", seats("abcde"), list("abcde"), 0)
        self.assertEqual((r.loser,r.transfers["f"]), ("f",-180))
        self.l.observe("C", seats("abcde"), [], 4, new_round=True)
        self.assertEqual(self.l.serial, 2)

    def test_midround_checkpoint_and_integrity(self):
        ledger = Ledger(4)
        initial = Round(list("abcd"), ["a"], ["a"], 4)
        ledger.correct("h1", seats("bcd"), initial, "手动补录")
        with self.assertRaises(ValueError):
            ledger.correct("h1", seats("abc"), initial, "名单错误")
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"state.json"
            ledger.save(path, "room")
            loaded = Ledger.load(path,"room")
            self.assertEqual(ledger.as_dict(), loaded.as_dict())
            loaded.observe("h2",seats("bcde"), [], 3)
            loaded.save(path,"room")
            self.assertEqual(Ledger.load(path,"room").current.total,4)
            with self.assertRaises(ValueError):
                Ledger.load(path,"another")
            data = json.loads(path.read_bytes())
            data["body"]["ledger"]["events"][1]["serial"] = 3
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                Ledger.load(path,"room")
            with self.assertRaises(ValueError):
                Ledger.from_dict(data["body"]["ledger"])

    def test_immutable_views(self):
        self.l.seats.clear()
        self.l.events[0]["seats"].clear()
        self.assertEqual(len(self.l.seats), 9)
        self.assertEqual(self.l.seats, self.l.events[0]["seats"])
