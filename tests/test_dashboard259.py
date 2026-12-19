"""Exercise the default launcher, resume and post-commit reports in temporary roots."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from poker_ai_pro import archive250, batch115 as batch, console120, dashboard259 as dash, train135


class Dashboard259(TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.out=StringIO()
        stream=redirect_stdout(self.out)
        stream.__enter__()
        self.addCleanup(stream.__exit__,None,None,None)
        self.args=dict(root=self.root,mode="normal",samples=4,hands=2,db=None)

    def test_main_menu_legacy_and_scenarios(self):
        with patch.object(batch,"home",return_value=self.root),patch("sys.argv",["console120"]),patch(
                "builtins.input",side_effect=["m","0","0"]):
            self.assertEqual(console120.main(),0)
        self.assertEqual(len(dash.LABELS),15)
        for label in dash.LABELS:
            self.assertIn(label,self.out.getvalue())
        self.assertIn("轻量模拟",self.out.getvalue())
        with patch("builtins.input",side_effect=["0"]):
            self.assertEqual(console120.main(["legacy"]),0)
        for number,scenario in ((6,"open"),(7,"single_raised"),(8,"vs_all_in"),(9,"contest")):
            with patch("builtins.input",side_effect=(["1"] if number in (6,7) else [])+["2手"]):
                args=console120.parser().parse_args(dash._training(number,self.root))
                self.assertEqual((args.mode,args.hands,args.scenario),("focused",2,scenario))

    def test_persisted_resource_settings_used_with_explicit_cli_override(self):
        with patch("builtins.input",side_effect=["15","1","85","256","0","0"]):
            dash.menu(self.root)
        with patch.object(train135,"run",wraps=train135.run) as run:
            self.assertEqual(console120.main(["train","--root",str(self.root),"--samples","4",
                                            "--hands","1","--mode","normal","--cpu-percent","95"]),0)
        self.assertEqual(run.call_args.kwargs["cpu_percent"],95)
        self.assertEqual(run.call_args.kwargs["min_free_mb"],256)
        with patch("builtins.input",side_effect=["2","1手","0"]),patch.object(console120,"execute") as start:
            dash.menu(self.root)
            self.assertEqual(start.call_args.args[0].cpu_percent,85)

    def test_interrupt_report_resume_original_task_no_repeated_hands(self):
        def interrupt(msg):
            if "已核验第 1 手" in msg:
                raise KeyboardInterrupt
        first=train135.run(**self.args,progress=interrupt)
        self.assertEqual(first["actual_hands"],1)
        self.assertTrue(Path(first["report259"]["markdown"]).is_file())
        saved=next(Path(first["directory"]).glob("unit-*/hand-*.json"))
        before=(saved.stat().st_mtime_ns,saved.read_bytes())
        self.assertEqual(dash.progress(self.root)["status"],"interrupted")
        archive250.control(self.root,"pause")
        result=dash.resume(self.root)
        self.assertEqual(result["directory"],first["directory"])
        self.assertEqual(result["actual_hands"],2)
        self.assertTrue(Path(result["report259"]["json"]).is_file())
        self.assertEqual(before,(saved.stat().st_mtime_ns,saved.read_bytes()))
        with patch.object(train135,"run",side_effect=AssertionError("already complete")):
            self.assertIsNone(dash.resume(self.root))
        target=self.root/"other"
        self.assertEqual(console120.main(["history-report",first["directory"],"--output",str(target)]),0)
        self.assertTrue(list(target.rglob("*.md")))

    def test_report_failure_preserves_training_and_archive(self):
        with patch.object(dash,"history_report",side_effect=OSError("no space")):
            result=train135.run(**self.args)
        self.assertEqual(result["actual_hands"],2)
        self.assertTrue(result["complete"])
        self.assertIn("附加报告未生成",self.out.getvalue())
        self.assertEqual(dash.progress(self.root)["status"],"completed")
        self.assertEqual(len(list(Path(result["directory"]).glob("unit-*/hand-*.json"))),2)
