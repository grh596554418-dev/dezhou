"""End-to-end fixtures generated in temporary directories, never the user's logs."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from poker_ai_pro import batch115, bench169 as b, dynamic167


class TestBench169(TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        run = dynamic167.run(seed=2, rounds=1, mode="short", bb=4, limit=1,
                             engine=True, samples=12, root=tmp.name)
        cls.source = Path(run["directory"])
        cls.path = cls.root / "bench.json"
        cls.stats = b.freeze([cls.source], cls.path)

    def test_freeze_rebuild_and_replay(self):
        self.assertEqual(b.verify(self.path, [self.source]), self.stats)
        copy = self.root / "second.json"
        b.freeze([self.source], copy)
        self.assertEqual(self.path.read_bytes(), copy.read_bytes())
        with self.assertRaises(OSError):
            b.freeze([self.source], copy)
        for group in b.GROUPS:
            cases = b.load(self.path, group)
            stats = self.stats[group]
            row = batch115.read(self.source / group / "000000.json")["hands"][0]
            self.assertEqual(len(row["engine"]), len(cases))
            self.assertEqual(stats["decisions"], stats["jams"] + stats["controls"])
            self.assertEqual(sum(r["decisions"] for r in stats["streets"].values()), len(cases))
            for case, note in zip(cases, row["engine"]):
                label = case["label"]
                self.assertEqual(label["hero_net_chips"], row["net"]["1"])
                self.assertEqual(label["group"], group)
                for key in ("input_sha256", "street", "index", "move", "options"):
                    self.assertEqual(label[key], note[key])
                self.assertTrue(b.repeat(case))
        with self.assertRaises(ValueError):
            b.load(self.path, "both")

    def test_private_labels_never_passed(self):
        case = b.load(self.path, "train")[0]
        case["label"]["secret"] = "future"
        case["record"]["label"] = "future"

        def spy(record, **options):
            self.assertEqual(set(record), {"input_snapshot"})
            self.assertEqual(record["input_snapshot"], case["record"]["input_snapshot"])
            self.assertNotIn("future", repr(record))
            self.assertEqual(options, dict(seed=case["seed"], samples=70, refine=False, sampling_risk=False))
            record.clear()
            return "ok"

        self.assertEqual(b.replay(case, solver=spy, samples=70), "ok")
        case["record"]["input_snapshot"]["secret"] = "future"
        with self.assertRaises(ValueError):
            b.replay(case, solver=spy)

    def test_jam_excludes_all_in_calls(self):
        jam = dict(kind="ALL_IN", target=100, high=10)
        fold = dict(seat=3, paid=0)
        call = dict(seat=2, paid=90)
        self.assertEqual(b._response([jam, fold, call], 0), dict(jam=True, called=True, callers=[2]))
        self.assertEqual(b._response([jam, fold], 0), dict(jam=True, called=False, callers=[]))
        for action in (dict(jam, high=100), dict(jam, high=120), dict(jam, kind="RAISE")):
            self.assertEqual(b._response([action, call], 0), dict(jam=False, called=None, callers=None))

    def test_refuse_mixed_or_forged_data(self):
        target = self.root / "reject.json"
        with self.assertRaises(ValueError):
            b.freeze([self.source, self.source], target)
        bot = dynamic167.run(seed=4, rounds=1, limit=1, root=self.root, engine=False)
        with self.assertRaises(ValueError):
            b.freeze([bot["directory"]], target)
        self.assertFalse(target.exists())
        data = batch115.read(self.path)
        label = data["cases"][0]["label"]
        label["hero_net_chips"] += 1
        batch115.publish(target, data)
        with self.assertRaises(ValueError):
            b.verify(target, [self.source])
        label["group"] = "holdout"
        mixed = self.root / "mixed.json"
        batch115.publish(mixed, data)
        with self.assertRaises(ValueError):
            b.load(mixed)
        target.write_bytes(target.read_bytes()[:-2])
        with self.assertRaises(ValueError):
            b.verify(target)
