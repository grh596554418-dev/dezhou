from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from poker_ai_pro import batch115 as batch, engine121, pair258, trace251


class Pair258(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.opts = dict(checkpoint=self.root,split="train",samples=4)
        p = patch.object(pair258.training121,"_rules",return_value="temporary")
        p.start()
        self.addCleanup(p.stop)

    def test_same_policy_separate_solves_and_verified_reuse(self):
        def run():
            return pair258.simulate(258,3,candidate="baseline",mode="normal",**self.opts)
        with patch.object(engine121,"policy",wraps=engine121.policy) as calls:
            rows = run()
            self.assertEqual(calls.call_count,sum(len(r[a]["decision_ms"]) for r in rows for a in ("old","new")))
        self.assertEqual([r["style"] for r in rows],list(pair258.STYLES["train"]))
        for r in rows:
            self.assertEqual(r["delta_bb"],0)
            self.assertEqual(r["old"]["worlds"],r["new"]["worlds"])
            self.assertEqual(r["old"]["decision_ev"],r["new"]["decision_ev"])
            self.assertTrue(all(t>=0 for t in r["old"]["decision_ms"]))
        with patch.object(engine121,"policy",side_effect=AssertionError("duplicate")):
            self.assertEqual(rows,run())
        with self.assertRaises(ValueError):
            pair258.simulate(258,3,candidate="wide",mode="normal",**self.opts)
        path = self.root/"pair-000000"/"new"/"hand-0000.json"
        data = batch.read(path)
        data["data"]["world"] = "altered"
        path.unlink()
        batch.publish(path,data)
        with self.assertRaises(ValueError):
            run()

    def test_negative_control_and_independent_branches(self):
        r, = pair258.simulate(258,1,candidate="always_fold",mode="normal",**self.opts)
        self.assertLess(r["delta_bb"],0)
        self.assertEqual(r["new"]["worlds"],r["old"]["worlds"])
        games = [batch.read(self.root/"pair-000000"/a/"hand-0000.json")["data"] for a in ("old","new")]
        self.assertNotEqual(games[0]["moves"],games[1]["moves"])
        self.assertIsNone(games[1]["engine_seat251"])
        self.assertEqual(games[1]["decisions"],[])
        for g in games:
            self.assertEqual(trace251.verify(g)["status"],"verified")
            self.assertEqual(g["evidence251"]["stacks"],games[0]["evidence251"]["stacks"])
            self.assertEqual(g["evidence251"]["deal"],games[0]["evidence251"]["deal"])

    def test_full_squid_and_incomplete_exclusion(self):
        r, = pair258.simulate(122,1,mode="squid",candidate="always_fold",baseline="always_fold",
                              bb=4,**self.opts)
        self.assertTrue(r["complete"])
        self.assertEqual(r["initial_holders"],[])
        self.assertEqual(r["delta_bb"],0)
        self.assertIn(r["old"]["transfer"],(-192,24))
        self.assertEqual(r["old"]["net"],r["old"]["chips"]+r["old"]["transfer"])
        self.assertEqual(r["old"]["hands"],sum(x["hands"] for x in r["old"]["positions"].values()))
        q, = pair258.simulate(123,1,mode="squid",candidate="lower",max_hands=1,
                              **dict(self.opts,checkpoint=self.root/"partial"))
        self.assertFalse(q["complete"])
        self.assertIsNone(q["delta_bb"])
        self.assertIsNone(q["new"]["net"])
        self.assertIsNone(q["new"]["transfer"])

    def test_disjoint_opponents_and_pause_between_arms(self):
        self.assertEqual(len(set().union(*pair258.STYLES.values())),9)
        old = self.root/"pair-000000"/"old"/"hand-0000.json"
        with self.assertRaises(TimeoutError):
            pair258.simulate(14,1,candidate="upper",should_stop=old.exists,**self.opts)
        stamp = old.stat().st_mtime_ns
        pair258.simulate(14,1,candidate="upper",**self.opts)
        self.assertEqual(old.stat().st_mtime_ns,stamp)
        with self.assertRaises(ValueError):
            pair258.simulate(12,1,candidate="unknown",**self.opts)
