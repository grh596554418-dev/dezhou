from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from poker_ai_pro import batch115, engine121, trace251, training121


class Decisions251(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)/"hands"
        self.options = dict(seed=0,hands=1,samples=5,checkpoint=self.folder,ledger=Path(temp.name)/"seeds")

    def rows(self):
        return [batch115.read(p) for p in (self.folder/"attempts251").glob("*.json")]

    def test_replay_without_timing_in_hash(self):
        report = training121.run(**self.options)
        game = report["units"][0]["games"][0]
        self.assertEqual(trace251.verify(game)["status"],"verified")
        record, = self.rows()
        self.assertEqual(record["status"],"committed")
        self.assertGreater(record["elapsed_ns"],0)
        for row,entry in zip(record["decisions"],game["log"],strict=True):
            self.assertGreater(row["elapsed_ns"],0)
            self.assertNotIn("elapsed_ns",entry)
            self.assertEqual(row["input_sha256"],entry["input_sha256"])
            self.assertEqual(len(entry["opponents"]),8)
            self.assertNotIn("holes",entry["input_snapshot"]["state"])
        with patch.object(engine121,"policy",side_effect=AssertionError("unexpected recomputation")):
            self.assertEqual(report,training121.run(**self.options))
        self.assertEqual(self.rows(),[record])
        for change in (dict(input_sha256="bad"),dict(target=-1),dict(actions=[]),dict(verification="blocked")):
            invalid = deepcopy(game)
            invalid["log"][0].update(change)
            self.assertNotEqual(trace251.verify(invalid)["status"],"verified")
        missing = deepcopy(game)
        missing["log"].pop()
        self.assertEqual(trace251.verify(missing)["status"],"incomplete")

    def test_failures_are_not_valid_checkpoints(self):
        for exc in (TimeoutError("test timeout"),ArithmeticError("test failure")):
            with patch("poker_ai_pro.base73.run",side_effect=exc),self.assertRaises(engine121.EngineError):
                training121.run(**self.options)
            self.assertFalse(any(self.folder.glob("*-baseline-*.json")))
        self.assertEqual({r["status"] for r in self.rows()},{"failed","timeout"})
        for row in self.rows():
            self.assertEqual(row["decisions"][0]["status"],"blocked")
            self.assertIn("input_snapshot",row["decisions"][0]["incomplete"])
        result = training121.run(**self.options)
        self.assertEqual(result["actual_hands"],1)
        self.assertEqual(sum(r["status"]=="committed" for r in self.rows()),1)
