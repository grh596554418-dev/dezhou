"""End-to-end audit tests against disposable training archives."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from poker_ai_pro import batch115 as batch, console120, drills254, dynamic252
from poker_ai_pro import random124, review255, scan256, training121


class Scan256(TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.cycle=self.root/"center135"/"job"/"cycle-000000"

    def test_training_paths_duplicate_experiments_and_holdout_review(self):
        folder=self.cycle/"normal"
        probe=folder/"hands-0"
        random124.play(5,samples=5,checkpoint=probe,ledger=self.root/"holdout119")
        shutil.copytree(probe,folder/"hands-1")
        training121.run(27,1,samples=5,checkpoint=folder/"test",ledger=self.root/"holdout119")
        test_file=next((folder/"test").glob("*-baseline-*.json"))
        review255.run(test_file,root=self.root,samples=4)
        dynamic252.run(4,1,checkpoint=self.cycle/"dynamic"/"train",limit=1,
                       samples=5,engine=True,mode="tail")
        sources=list(self.cycle.rglob("*.json"))
        original={s:s.read_bytes() for s in sources}
        result=scan256.run(root=self.root,reviews=1,samples=5)
        self.assertEqual(result["counts"]["holdout"],1)
        self.assertEqual(result["counts"]["unlinked_reviews"],1)
        self.assertEqual(result["counts"]["new_reviews"],1)
        self.assertGreater(result["counts"]["duplicate"],0)
        self.assertTrue(any("/dynamic/train/" in r["ref"] for r in result["sources"]))
        self.assertFalse(any("/test/" in r["ref"] for r in result["sources"]))
        self.assertEqual(result["groups"]["training"]["reviewed"],0)
        self.assertFalse(result["auto_deploy"])
        self.assertEqual(original,{s:s.read_bytes() for s in sources})

    def test_drills_standalone_reviews_and_low_sample_upgrade(self):
        trial=drills254.run(root=self.root,kind="random",samples=5)
        case=Path(trial["directory"])/"case-000000.json"
        review255.run(case,root=self.root,samples=4)
        review255.run(case,root=self.root,samples=5)
        review255.run(root=self.root,scenario="river_value",baseline_samples=5,samples=5)
        record=scan256.run(root=self.root,reviews=2,samples=30)
        self.assertEqual(record["counts"]["existing_reviews"],2)
        self.assertEqual(record["counts"]["new_reviews"],2)
        self.assertEqual(record["counts"]["duplicate_reviews"],1)
        self.assertEqual(record["groups"]["training"]["decisions"],0)
        for group in ("random","focused"):
            self.assertEqual(record["groups"][group]["decisions"],1)
            self.assertEqual(record["groups"][group]["reviewed"],1)
        with patch.object(review255,"run",side_effect=AssertionError("duplicate review")):
            second=scan256.run(root=self.root,reviews=2,samples=30)
        self.assertEqual(second["groups"],record["groups"])

    def test_damaged_missing_and_legacy_are_not_strategy_leaks(self):
        probe=self.cycle/"normal"/"hands-0"
        probe.mkdir(parents=True)
        batch.publish(probe/"hand-0.json",dict(data=dict(log=[])))
        (probe/"hand-1.json").write_text("{}",encoding="utf8")
        with redirect_stdout(StringIO()):
            report=console120.execute(console120.parser().parse_args(
                ["leak-scan","--root",str(self.root),"--reviews","0"]))
        self.assertEqual(len(report["excluded"]),2)
        self.assertFalse(report["sources"])
        self.assertEqual(batch.read(report["report_path"])["counts"]["legacy"],1)
        self.assertFalse(any(item["confirmed"] for item in report["groups"].values()))

    def test_resealed_source_detected_by_original_index(self):
        run=drills254.run(root=self.root,samples=5)
        case=Path(run["directory"])/"case-000000.json"
        data=batch.read(case)
        data["decision"]["actions"][-1]["chip_ev"]+=2
        case.write_text(batch._json(dict(data=data,sha256=batch._digest(data))),encoding="utf8")
        report=scan256.run(root=self.root,reviews=0)
        self.assertEqual(len(report["excluded"]),1)
        self.assertFalse(report["sources"])
