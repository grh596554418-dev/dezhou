import io
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from poker_ai_pro import train135 as center, console120, report135


class Center135(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.args = dict(root=self.root,mode="normal",seconds=60,once=True,samples=8,db=None)

    def test_menu_and_cli(self):
        parser = console120.parser()
        q = parser.parse_args(["train","--hours","0.1","--mode","mixed","--no-db"])
        self.assertIsNone(q.db)
        self.assertIsNone(q.samples)
        with patch("builtins.input",side_effect=["13","0.05","0"]),patch.object(
                console120,"execute") as run,redirect_stdout(io.StringIO()):
            self.assertEqual(console120._menu(),0)
        self.assertEqual(run.call_args.args[0].hours,.05)
        with self.assertRaises(ValueError):
            center.run(**dict(self.args,seconds=-1))

    def test_auto_db_only_from_project_directory(self):
        fake = self.root/"project"/"poker_ai_pro"/"train135.py"
        fake.parent.mkdir(parents=True)
        other = self.root/"poker_ai_pro_history.sqlite"
        other.touch()
        with patch.object(center,"__file__",str(fake)):
            self.assertIsNone(center.history())
            expected = fake.parent.parent/other.name
            expected.touch()
            self.assertEqual(center.history(),expected)

    def test_stop_marker_and_deadline(self):
        marker = self.root/"center135"/"STOP"
        marker.parent.mkdir()
        marker.touch()
        with patch.object(center.random124,"play",side_effect=AssertionError("scheduled")):
            self.assertFalse(center.run(**self.args)["complete"])
            marker.unlink()
            with patch.object(center,"monotonic",side_effect=[0.,1.,1.]):
                self.assertFalse(center.run(**dict(self.args,seconds=.5))["complete"])
        self.assertFalse((self.root/"holdout119").exists())

    def test_full_mode_coverage_and_small_smoke(self):
        self.assertEqual([center.probe_count(True,x) for x in (False,True)],[9,2])
        self.assertEqual([center.probe_count(False,x) for x in (False,True)],[1,1])
        self.assertEqual({center.random124.layout(i)["button"] for i in range(51,60)},set(range(1,10)))

    def test_effective_evidence_can_reverse_initial_order(self):
        plan = dict(order=["jam127","entry129"],scores=dict(jam127=10,entry129=9))
        reviews = dict(jam127=dict(cases=1,support=.01),entry129=dict(cases=3,support=2))
        self.assertEqual(report135.focus(plan,reviews),"preflop")
        reviews["entry129"]["support"] = 0
        self.assertEqual(report135.focus(plan,reviews),"jam_odds")

    def test_evidence_changes_model_focus(self):
        candidates = ["jam127","entry129"]
        plan = dict(order=candidates,scores=dict(jam127=8,entry129=3))
        cases = dict(jam127=dict(cases=1),entry129=dict(cases=1))
        self.assertEqual(report135.focus(plan,cases),"jam_odds")
        cases["jam127"]["cases"] = 0
        self.assertEqual(report135.focus(plan,cases),"preflop")
        cases["entry129"]["cases"] = 0
        self.assertIsNone(report135.focus(plan,cases))

    def test_interrupted_probe_then_resume_end_to_end(self):
        def interrupt(msg):
            if "已结算" in msg:
                raise KeyboardInterrupt
        paused = center.run(**self.args,progress=interrupt)
        self.assertFalse(paused["complete"])
        with patch.object(center.random124,"play",side_effect=AssertionError("duplicate work")):
            result = center.run(**self.args)
        self.assertTrue(result["complete"])
        self.assertEqual(result["directory"],paused["directory"])
        track = result["tracks"]["normal"]
        self.assertEqual(set(track["reviews"]),set(report135.TOPICS))
        self.assertEqual(track["profile"]["status"],"not_provided")
        self.assertFalse(track["evaluate"]["accepted"])
        self.assertGreaterEqual(track["evaluate"]["seed"],track["search"]["seed"]+3)
        self.assertIn("独立留出",Path(result["summary"]).read_text(encoding="utf-8-sig"))
        self.assertTrue((Path(result["directory"])/"progress.log").is_file())
        story = Path(result["summary"]).read_text(encoding="utf-8-sig")
        self.assertIn("有效样本",story)
        self.assertIn("单手输赢",story)
        self.assertIn("实际选择",story)
        self.assertEqual(track["hand_counts"],[1,track["search"]["hands"],track["evaluate"]["hands"]])
