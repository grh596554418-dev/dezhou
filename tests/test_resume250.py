"""Temporary training roots only, with no resolver access to production history."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from poker_ai_pro import archive250, batch115, training121, train135


class Resume250(TestCase):
    def setUp(self):
        sandbox = TemporaryDirectory()
        self.addCleanup(sandbox.cleanup)
        self.root = Path(sandbox.name)
        self.opts = dict(root=self.root,db=None,seconds=60,mode="normal",once=True,samples=8)

    def test_engine_dependencies_not_display_release_control_checkpoint(self):
        package = self.root/"package"
        (package/"offline_review").mkdir(parents=True)
        (package/"engine121.py").write_text(
            "from . import policy\nfrom .live_panel_version import LIVE_PANEL_VERSION\n",encoding="utf8")
        (package/"policy.py").write_text("def run():\n    from .math import settle\n",encoding="utf8")
        solver = package/"math.py"
        solver.write_bytes(b"settle=3\r\n")
        version = package/"live_panel_version.py"
        version.write_bytes(b"LIVE_PANEL_VERSION=250")
        stop = self.root/"center135"/"STOP"
        stop.parent.mkdir()
        stop.touch()
        with patch.object(training121,"package_roots",[package]):
            first = train135.run(**self.opts)
            old = Path(first["directory"])/"config.json"
            frozen = old.read_bytes()
            replay = dict(seed=137,hands=1,samples=8,checkpoint=self.root/"compare",
                          ledger=self.root/"separate-seeds")
            original = training121.run(**replay)
            version.write_bytes(b"LIVE_PANEL_VERSION=251")
            (package/"offline_review"/"panel.py").write_bytes(b"theme='dark'")
            solver.write_bytes(b"settle=3\n")
            second = train135.run(**dict(self.opts,workers=2,seconds=1))
            self.assertEqual(first["directory"],second["directory"])
            self.assertEqual(first["rules"],second["rules"])
            with patch.object(training121,"_game",side_effect=AssertionError("duplicate hand")):
                self.assertEqual(training121.run(**replay),original)
            solver.write_bytes(b"settle=4\n")
            changed = train135.run(**self.opts)
            self.assertNotEqual(changed["directory"],first["directory"])
            self.assertNotEqual(changed["rules"],first["rules"])
            with self.assertRaisesRegex(ValueError,"Checkpoint"):
                training121.run(**replay)
            self.assertEqual(old.read_bytes(),frozen)
            self.assertFalse((self.root/"holdout119").exists())

    def test_hard_exit_then_interrupt_after_next_stage_preserves_hand(self):
        script = """
import os,sys
sys.path.insert(0,sys.argv[1])
from poker_ai_pro import train135
def crash(msg):
    if '已结算' in msg:
        os._exit(71)
train135.run(root=sys.argv[2],db=None,seconds=60,mode='normal',once=True,samples=8,progress=crash)
"""
        child = subprocess.run([sys.executable,"-B","-X","utf8","-c",script,
                                str(Path(train135.__file__).resolve().parents[1]),str(self.root)],
                               cwd=self.root,timeout=90,capture_output=True)
        self.assertEqual(child.returncode,71,child.stderr.decode("utf8",errors="replace"))
        track, = (self.root/"center135").glob("*/cycle-*/normal")
        proofs = [track/"start.json",track/"hands-0"/"hand-0.json",track/"probe-0.json"]
        frozen = [(f.read_bytes(),f.stat().st_mtime_ns) for f in proofs]
        prior = sorted((self.root/"holdout119").glob("reservation-*.json"))
        def stop(msg):
            if "已复核" in msg or "没有有效案例" in msg:
                raise KeyboardInterrupt
        with patch.object(train135,"_probe",side_effect=AssertionError("repeated a committed probe")):
            report = train135.run(**self.opts,progress=stop)
        self.assertEqual(report["status"],"用户中断")
        self.assertEqual(report["actual_hands"],1)
        self.assertEqual(frozen,[(f.read_bytes(),f.stat().st_mtime_ns) for f in proofs])
        self.assertEqual(prior,sorted((self.root/"holdout119").glob("reservation-*.json")))
        resumed,crashed = archive250.catalog(self.root)["sessions"]
        self.assertEqual(resumed["resumed_from"],crashed["id"])
        self.assertEqual(crashed["status"],"interrupted")
        self.assertEqual(json.loads(resumed["outcome"])["status"],"用户中断")

    def test_deadline_and_invalid_complete_marker(self):
        result = train135.run(**dict(self.opts,seconds=1e-8))
        entry, = archive250.catalog(self.root)["sessions"]
        self.assertEqual(entry["status"],"paused")
        self.assertEqual(json.loads(entry["outcome"])["status"],"已到时间预算")
        bad = Path(result["directory"])/"cycle-000001"
        bad.mkdir()
        batch115.publish(bad/"complete.json",{"normal":{}})
        with self.assertRaises(ValueError):
            train135.run(**self.opts)
        self.assertFalse((self.root/"holdout119").exists())
