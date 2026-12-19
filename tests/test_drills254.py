"""Real exercise decisions in disposable roots, separate from all profit reports."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from poker_ai_pro import archive250, batch115 as batch, console120, drills254 as drills, engine121


class Drills254(TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)

    def test_isolated_random_and_focused_legal_decisions(self):
        a=drills.run(root=self.root,samples=5)
        b=drills.run(root=self.root,kind="focused",scenario="river_value",count=2,samples=5)
        self.assertEqual(b["groups"]["street"]["river"]["verified"],2)
        self.assertEqual(a["groups"]["scenario"]["random"]["verified"],1)
        self.assertNotEqual(Path(a["directory"]).parent,Path(b["directory"]).parent)
        for item in (a,b):
            folder=Path(item["directory"])
            summary=batch.read(folder/"summary.json")
            self.assertFalse(summary["include_in_profit"])
            self.assertFalse(set(summary)&{"profit","net","chips","rake","combined","units"})
            for file in folder.glob("case-*.json"):
                saved=batch.read(file)
                entry=saved["decision"]
                self.assertTrue(entry["actions"])
                self.assertEqual(entry["verification"],"verified")
                self.assertEqual(entry["seq"],saved["case"]["target"]["seq"])
                self.assertEqual(entry["seq"]-1,len(entry["input_snapshot"]["replay"]["panel_route"]))
            self.assertEqual(drills.replay(folder)["verified"],item["complete"])
        self.assertFalse(any((self.root/name).exists() for name in ("runs","reports","center135","holdout119")))
        self.assertEqual(len(archive250.catalog(self.root)["sessions"]),2)
        with self.assertRaises(ValueError):
            drills.run(root=self.root,kind="random",scenario="open")

    def test_interruption_resume_no_duplicate_and_tampered_candidate(self):
        args=dict(root=self.root,kind="focused",scenario="open",bb=4,squid=False,samples=5,count=2)
        stopped=drills.run(**args,should_stop=iter([False,True]).__next__)
        self.assertEqual(stopped["status"],"stopped")
        with patch.object(drills,"decide",wraps=drills.decide) as solve:
            result=drills.run(**args)
            self.assertEqual(result["complete"],2)
            self.assertEqual(solve.call_count,1)
        folder=Path(result["directory"])
        self.assertEqual(len(list((folder/"attempts251").glob("*.json"))),2)
        damaged=self.root/"tampered"
        damaged.mkdir()
        batch.publish(damaged/"config.json",batch.read(folder/"config.json"))
        data=batch.read(folder/"case-000000.json")
        data["decision"]["actions"][0]["total_ev"]+=1.
        batch.publish(damaged/"case-000000.json",data)
        with self.assertRaises(ValueError):
            drills.replay(damaged)

    def test_timeout_excluded_and_retried(self):
        with patch.object(drills,"decide",side_effect=TimeoutError("expired")):
            failed=drills.run(root=self.root,samples=5)
        self.assertEqual(failed["complete"],0)
        folder=Path(failed["directory"])
        self.assertFalse((folder/"case-000000.json").exists())
        attempt=batch.read(next((folder/"attempts251").glob("*.json")))
        self.assertEqual(attempt["status"],"timeout")
        self.assertEqual(drills.run(root=self.root,samples=5)["complete"],1)

    def test_cli_menu_and_replay(self):
        with patch("builtins.input",side_effect=["2","open","2","4","1","254"]),redirect_stdout(StringIO()):
            argv=drills.prompt("16")
            result=console120.execute(console120.parser().parse_args(
                   argv+["--root",str(self.root),"--samples","5"]))
            self.assertEqual(console120.main(["drill-replay",result["directory"]]),0)
