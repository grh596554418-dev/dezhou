from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from poker_ai_pro import batch115 as batch, dynamic167, dynamic252 as game
from poker_ai_pro.round162 import Round


class Dynamic252(unittest.TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        fingerprint = patch.object(game.training121,"_rules",return_value="test")
        fingerprint.start()
        self.addCleanup(fingerprint.stop)

    def test_stop_then_resume_once_and_keep_old_holder(self):
        folder = self.root/"round-000000"
        first = folder/"hand-0000.json"
        opts = dict(checkpoint=self.root,mode="replace",engine=False,bb=4,limit=128)
        with self.assertRaises(TimeoutError):
            game.run(252,1,should_stop=first.exists,**opts)
        before = first.read_bytes()
        with self.assertRaises(ValueError):
            game.run(252,1,**dict(opts,bb=6))
        with patch.object(dynamic167,"simulate",wraps=dynamic167.simulate) as calls:
            a = game.run(252,1,**opts)
            self.assertEqual(calls.call_count,a["hands"]-1)
        self.assertEqual(first.read_bytes(),before)
        with patch.object(dynamic167,"simulate",side_effect=AssertionError):
            self.assertEqual(game.verify(self.root),a)
            self.assertEqual(game.run(252,1,**opts),a)
        old = batch.read(first)["game"]["seats"]["2"]
        second = batch.read(folder/"hand-0001.json")["game"]
        self.assertIn(old,second["state"]["away"])
        self.assertIn(old,second["state"]["holders"])
        self.assertNotIn(second["seats"]["2"],second["state"]["holders"])
        result = batch.read(folder/"result.json")
        self.assertEqual(result["transfers"][old],24)
        self.assertEqual(result["transfers"][result["loser"]],-9*24)
        self.assertEqual(sum(result["combined"].values()),-a["rake"])
        self.assertEqual(a["hero_chips"]+a["hero_squid"],a["combined"])

    def test_return_and_lock(self):
        game.run(1,1,checkpoint=self.root,mode="return",engine=False,limit=3)
        folder = self.root/"round-000000"
        rows = [batch.read(path)["game"] for path in sorted(folder.glob("hand-*.json"))]
        old = rows[0]["seats"]["2"]
        self.assertNotIn("2",rows[1]["seats"])
        self.assertEqual(rows[2]["seats"]["2"],old)
        self.assertIn(old,rows[2]["state"]["holders"])
        for a in rows[2]["evidence251"]["actions"]:
            self.assertIn(2,a["before"]["holders"])
        path = folder/"hand-0002.json"
        fake = batch.read(path)
        fake["game"]["state"]["holders"].remove(old)
        path.unlink()
        batch.publish(path,fake)
        with self.assertRaises(ValueError):
            game.verify(self.root)

    def test_main_split_repeat_side_and_auto_final(self):
        slots = dict(enumerate("abcd",1))
        state = Round("a b c d".split(),["d"])
        side = {"winners":[3]}
        for main in ([1,2],[4]):
            self.assertEqual(game._awards(state,slots,[{"winners":main},side]),[])
        self.assertEqual(game._awards(state,slots,[{"winners":[1]},side]),["a"])
        del slots[2]
        state = state.lineup(slots.values())
        self.assertEqual(game._awards(state,slots,[{"winners":[1]}]),["a","c"])
        self.assertEqual(state.after_hand(["a"]).transfers["b"],-108)

    def test_mixed_stream_and_excluded(self):
        a = game.run(0,9,checkpoint=self.root,stream="holdout",engine=False,limit=4)
        self.assertEqual(set(a["modes"]),set(dynamic167.MODES))
        self.assertEqual(a["stalled"],1)
        self.assertEqual(a["excluded"],a["stalled"]+a["limit"])
        self.assertEqual(a,game.verify(self.root))
        rounds = [batch.read(p) for p in self.root.glob("round-*/result.json")]
        self.assertTrue(all(r["seed"]%2==1 for r in rounds))
        for r in rounds:
            if r["status"]!="settled":
                self.assertIsNone(r["combined"])
                self.assertIsNone(r["transfers"])
        self.assertEqual(a["rake"],sum(r["rake"] for r in rounds if r["status"]=="settled"))

    def test_engine_binding(self):
        a = game.run(252,1,checkpoint=self.root,samples=8,bb=4,limit=1)
        self.assertGreater(a["engine_actions"],0)
        self.assertEqual(a["combined"],0)
        self.assertEqual(game.verify(self.root),a)
        (self.root/"round-000000"/"hand-0000.json").unlink()
        with self.assertRaises(ValueError):
            game.run(252,1,checkpoint=self.root,samples=8,bb=4,limit=1)
