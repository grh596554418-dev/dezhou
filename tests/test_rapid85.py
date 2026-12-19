"""Optional OCR diagnostics, without any dependency on installed OCR software."""
from importlib import metadata
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from PIL import Image

try:
    from poker_ai_pro import rapid85
except ModuleNotFoundError as exc:
    if exc.name != "poker_ai_pro":
        raise
    import rapid85


class Rapid85(TestCase):
    def setUp(self):
        self.image = Image.new("RGB", (72, 22), "white")
        self.addCleanup(self.image.close)
        self.job = ("seat.1.bet", "number", self.image, 60)
        self.command = self.enterContext(patch.object(rapid85.subprocess, "run"))

    def response(self, data, jobs=None):
        self.command.return_value = subprocess.CompletedProcess(
            [], 0, json.dumps(data).encode("ascii"))
        with patch.object(rapid85, "_roots", return_value=["ort", "deps"]):
            return rapid85.compare(jobs or [self.job])

    def test_batch_templates_are_preserved_and_not_sent_to_worker(self):
        jobs = [self.job, ("name", "name", self.image, "测试昵称"),
                ("unknown", "number", self.image, None), ("zero", "number", self.image, 0)]
        q = self.response([["600", .99], ["测试昵称", .92], ["30", .95], ["0", .88]], jobs)
        self.assertEqual(q["status"], "ok")
        self.assertEqual(q["conflicts"], ["seat.1.bet"])
        self.assertEqual([r["template"] for r in q["rows"]], [60, "测试昵称", None, 0])
        self.assertEqual([r["candidate"] for r in q["rows"]], [600, "测试昵称", 30, 0])
        self.assertEqual([r["comparison"] for r in q["rows"]],
                         ["conflict", "agree", "unverified", "agree"])
        self.command.assert_called_once()
        argv = self.command.call_args.args[0]
        self.assertEqual(argv[:3], [sys.executable, "-I", "-S"])
        self.assertEqual(argv[-3:], ["--worker", "ort", "deps"])
        opts = self.command.call_args.kwargs
        self.assertTrue(0 < opts["timeout"] <= 8)
        payload = json.loads(opts["input"])
        self.assertEqual(len(payload), 4)
        self.assertTrue(all(row[:2] == [72, 22] and len(row) == 3 for row in payload))
        self.assertEqual(self.image.getpixel((0, 0)), (255, 255, 255))

    def test_no_inferred_digits_or_automatic_name_match(self):
        for text in ("", "80時", "1.2", "060", "６０", "6O", "6 0", "60人", "-2", " 60"):
            q = self.response([[text, .99]])
            self.assertIsNone(q["rows"][0]["candidate"])
            self.assertFalse(q["conflicts"])
        job = ("name", "name", self.image, "昵称甲")
        row = self.response([["昵称乙", .999]], [job])["rows"][0]
        self.assertEqual((row["template"], row["comparison"]), ("昵称甲", "conflict"))

    def test_absent_or_unapproved_distribution_never_starts_worker(self):
        with patch.object(metadata, "distribution", side_effect=metadata.PackageNotFoundError):
            self.assertEqual(rapid85.compare([self.job])["status"], "unavailable")
        for pin in ("1.32.0", "1.20.0", "1.20.1+dev"):
            with patch.object(metadata, "distribution", return_value=SimpleNamespace(version=pin)):
                self.assertEqual(rapid85.compare([self.job])["status"], "unsupported_version")
        with self.assertRaises(RuntimeError):
            rapid85._worker(["ort", "deps"])
        self.command.assert_not_called()

    def test_installation_integrity_checked_before_import(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            meta = root/"onnxruntime-1.20.1.dist-info"
            meta.mkdir()
            (meta/"METADATA").write_text("Name: onnxruntime\nVersion: 1.20.1\n", encoding="utf-8")
            (meta/"RECORD").write_text("onnxruntime/__init__.py,sha256=bad,1\n", encoding="utf-8")
            (root/"onnxruntime").mkdir()
            (root/"onnxruntime"/"__init__.py").write_text("raise AssertionError()", encoding="utf-8")
            with self.assertRaises(ValueError):
                rapid85._verify([str(root), str(root)])
        self.command.assert_not_called()

    def test_failure_paths_preserve_templates(self):
        with patch.object(rapid85, "_roots", return_value=["ort", "deps"]):
            self.command.side_effect = subprocess.TimeoutExpired(["worker"], .2)
            q = rapid85.compare([self.job], timeout=.2)
            self.assertEqual(q["status"], "timeout")
            self.assertEqual(q["rows"][0]["template"], 60)
            self.command.side_effect = None
            self.command.return_value = subprocess.CompletedProcess([], -1, b"")
            self.assertEqual(rapid85.compare([self.job])["status"], "worker_failed")
        for bad in ([], [[None, .4]], [["600", float("nan")]], [["600", 1.1]], [["600", .8], []]):
            q = self.response(bad)
            self.assertEqual(q["status"], "invalid_response")
            self.assertEqual(q["rows"][0]["template"], 60)
            self.assertIsNone(q["rows"][0]["candidate"])
            self.assertFalse(q["conflicts"])

    def test_batch_limits_and_wrong_inputs_are_rejected_locally(self):
        self.assertEqual(rapid85.compare([])["status"], "empty")
        with Image.new("RGB", (834, 1478)) as screen:
            for jobs in ([self.job, self.job], [("screen", "name", screen, None)],
                         [("a", "number", self.image, True)], [("b", "bad", self.image, None)],
                         [(str(i), "name", self.image, None) for i in range(65)]):
                self.assertEqual(rapid85.compare(jobs)["status"], "invalid_input")
        self.assertEqual(rapid85.compare([self.job], timeout=0)["status"], "invalid_input")
        self.command.assert_not_called()
