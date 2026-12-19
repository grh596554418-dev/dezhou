from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from poker_ai_pro.offline_review.b669_152 import fixture,reproduce,INPUT
from poker_ai_pro.base73 import digest,run
from poker_ai_pro.offline_review.recheck150 import _choice


class Historical(TestCase):
    def test_real_prefix_identity_and_authenticated_low_budget_check(self):
        record=fixture()
        self.assertEqual(digest(record["input_snapshot"]),INPUT)
        self.assertEqual(record["input_snapshot"]["replay"]["frame"],676)
        result=run(record,seed=21,samples=400,refine=False,sampling_risk=True)
        _,review=_choice(result,record)
        self.assertIn("causes149",review)
        self.assertIn("collapse151",review)

    def test_wrong_database_never_silently_falls_back(self):
        with TemporaryDirectory() as folder:
            db=Path(folder)/"wrong.db"
            db.write_bytes(b"wrong")
            with self.assertRaises(ValueError):
                reproduce(db)
            self.assertEqual(db.read_bytes(),b"wrong")
