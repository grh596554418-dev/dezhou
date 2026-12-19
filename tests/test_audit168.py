from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from poker_ai_pro import audit168, batch115, dynamic167


class Audit168(TestCase):
    def make(self, **kwargs):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(dynamic167.run(root=tmp.name,**kwargs)["directory"])

    def invalid(self, relative, edit):
        original = batch115.read
        # Simulate logically invalid but hash-verified log contents.
        def altered(path):
            record = original(path)
            if path==self.path/relative:
                edit(record)
            return record
        with patch.object(batch115,"read",side_effect=altered):
            with self.assertRaises(ValueError):
                audit168.audit(self.path)

    def test_mixed_and_holdout(self):
        self.make(rounds=9,limit=3)
        report = audit168.audit(self.path)
        self.assertEqual(report["train"]["rounds"],9)
        self.assertEqual(report["holdout"]["rounds"],3)
        self.assertEqual(report["train"]["stalled"],1)
        self.assertEqual(report["train"]["engine_actions"],0)
        output = StringIO()
        with redirect_stdout(output):
            audit168.main([str(self.path)])
        for token in ("训练核验通过","独立留出核验通过","ALL_IN","低采样","抽水"):
            self.assertIn(token,output.getvalue())

    def test_hash_and_seed(self):
        self.make(rounds=1,limit=1)
        self.invalid("holdout/000000.json",lambda u:u.update(seed=334))
        self.invalid("report.json",lambda r:r["streams"]["train"].update(hands=2))
        file = self.path/"train"/"000000.json"
        file.write_bytes(file.read_bytes()+b"invalid")
        with self.assertRaises(ValueError):
            audit168.audit(self.path)

    def test_stalled_and_truncated(self):
        self.make(rounds=1,mode="stall",limit=3)
        report = audit168.audit(self.path)["train"]
        self.assertEqual(report["hero_squid"],0)
        self.invalid("train/000000.json",lambda u:u.update(transfers={"payer":-24,"winner":24}))
        self.invalid("train/000000.json",lambda u:u["hands"].pop())
        self.invalid("train/000000.json",lambda u:u["hands"][1]["state"].update(away=[]))

    def test_cash_and_awards(self):
        self.make(rounds=1,limit=1)
        for edit in (lambda u:u["hands"][0]["net"].update({"1":4000}),
                     lambda u:u["hands"][0].update(awards=["unknown"]),
                     lambda u:u["hands"][0]["actions"][0].update(pot=0)):
            self.invalid("train/000000.json",edit)

    def test_engine_actions(self):
        self.make(rounds=1,mode="short",engine=True,limit=1,samples=12)
        report = audit168.audit(self.path)["train"]
        self.assertGreater(report["engine_actions"],0)
        self.assertEqual(report["engine_actions"],report["hero_actions"])
        for edit in (dict(verified="skipped"),dict(move=["ALL_IN",-1]),dict(input_sha256="0"*64)):
            self.invalid("train/000000.json",lambda u:u["hands"][0]["engine"][0].update(edit))
