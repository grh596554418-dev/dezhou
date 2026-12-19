import json
from math import log
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from poker_ai_pro import replay133 as replay
from tests.test_profiles132 import rows,database


class Replay133(TestCase):
    def test_read_only_real_schema_and_redaction(self):
        with TemporaryDirectory() as tmp:
            db=Path(tmp)/"history.sqlite"
            database(db)
            before=db.read_bytes()
            report=replay.audit(db)
            self.assertEqual(report["status"],"screened")
            self.assertFalse(report["enough_evidence"])
            self.assertEqual(report["metrics"]["train_hands"],20)
            self.assertEqual(report["metrics"]["sources"],2)
            self.assertEqual(report["metrics"]["excluded_late_or_tied"],0)
            self.assertEqual(len(report["replay"]),7)
            self.assertNotIn("personal_train",json.dumps(report))
            self.assertEqual(db.read_bytes(),before)

    def test_equal_time_future_and_source_tails_are_excluded(self):
        sample=rows()
        changed=[*sample,dict(sample[0],hand=22,at=1008,action="raise"),
                 dict(sample[0],hand=23,at=2000,action="raise")]
        base=replay._replay(sample)
        other=replay._replay(changed)
        self.assertEqual(base["replay"],other["replay"])
        self.assertEqual(other["metrics"]["excluded_late_or_tied"],2)
        self.assertNotIn("hidden-",json.dumps(other))
        held=[dict(r,action="raise") if i>=8 else r for i,r in enumerate(sample)]
        actual=replay._replay(held)
        for old,new in zip(base["replay"],actual["replay"],strict=True):
            self.assertEqual(old["forecast"],new["forecast"])
            self.assertAlmostEqual(new["logloss"],-log(new["forecast"][2]))
            fold,call,raise_p=new["forecast"]
            self.assertAlmostEqual(new["brier"],fold**2+call**2+(raise_p-1)**2)

    def test_source_weighting_and_duplicate_hand_rejection(self):
        sample=rows()
        result=replay._replay(sample)
        duplicate=dict(sample[-1],seq=2)
        after=replay._replay(sample+[duplicate])
        self.assertEqual(after["metrics"]["candidate_brier"],result["metrics"]["candidate_brier"])
        with self.assertRaises(ValueError):
            replay._replay(sample+[dict(sample[-1],hand=0)])

    def test_missing_and_inadequate_sources(self):
        self.assertEqual(replay.audit(None)["status"],"not_provided")
        self.assertEqual(replay._replay(rows(8))["status"],"insufficient")
        tied=[dict(r,at=1000) for r in rows()]
        self.assertEqual(replay._replay(tied)["reason"],"training_prefix")
