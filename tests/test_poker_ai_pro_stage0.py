import copy
from contextlib import closing
from io import BytesIO
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic_ns
import unittest
from unittest.mock import Mock
import zipfile

from PIL import Image

from poker_ai_pro.audit import audit, audit_source, hash_file
from poker_ai_pro.capture import AdbSource, CaptureError, LocalPngSource
from poker_ai_pro.rules import load_rules, validate_rules


def png(size=(831, 1475)):
    buffer = BytesIO()
    with Image.new("RGB", size, (12, 34, 56)) as image:
        image.save(buffer, format="PNG")
    return buffer.getvalue()


def deadline():
    return monotonic_ns() + 5_000_000_000


class StageZeroTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.image = png()

    def setUp(self):
        folder = TemporaryDirectory(prefix="poker-pro-test-")
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def assert_capture_status(self, expected, callback):
        with self.assertRaises(CaptureError) as ctx:
            callback()
        self.assertEqual(ctx.exception.status, expected)

    def local(self, data, name="one.png"):
        path = self.root / name
        path.write_bytes(data)
        source = LocalPngSource(path)
        self.addCleanup(source.close)
        source.open()
        return source

    def run_cli(self, *args):
        return subprocess.run([sys.executable, "-m", "poker_ai_pro", *map(str, args)],
                              cwd=Path(__file__).resolve().parents[1], capture_output=True,
                              text=True, timeout=15, check=False)

    def test_png_read_frame_and_close(self):
        source = self.local(self.image)
        frame = source.read(deadline())
        self.assertEqual((frame.width, frame.height), (831, 1475))
        self.assertEqual(frame.content_rect, (0, 0, 831, 1475))
        self.assertEqual(frame.pixels[:3], bytes((12, 34, 56)))
        self.assertEqual(frame.id, f"{frame.source_id}:1")
        self.assertTrue(frame.wall_utc.endswith("+00:00"))
        self.assert_capture_status("end", lambda: source.read(deadline()))
        source.close()
        source.close()
        self.assert_capture_status("not_open", lambda: source.read(deadline()))

    def test_directory_order_and_frame_identity(self):
        for name in ("02.png", "01.PNG"):
            (self.root / name).write_bytes(self.image)
        (self.root / "other.txt").write_text("skip")
        source = LocalPngSource(self.root)
        source.open()
        first, second = (source.read(deadline()) for _ in range(2))
        self.assertEqual(Path(first.file).name, "01.PNG")
        self.assertEqual(Path(second.file).name, "02.png")
        self.assertNotEqual(first.id, second.id)
        self.assertLess(first.monotonic_ns, second.monotonic_ns)
        source.close()

    def test_bad_size_has_actual_and_expected(self):
        source = self.local(png((1600, 900)))
        with self.assertRaises(CaptureError) as ctx:
            source.read(deadline())
        self.assertEqual(ctx.exception.status, "unsupported_size")
        self.assertEqual(ctx.exception.details["actual"], [1600, 900])

    def test_missing_file_and_empty_directory(self):
        self.assert_capture_status("missing_file", LocalPngSource(self.root / "missing.png").open)
        self.assert_capture_status("no_frames", LocalPngSource(self.root).open)

    def test_decode_failure_and_retry_after_expiry(self):
        source = self.local(b"broken")
        self.assert_capture_status("decode_failed", lambda: source.read(deadline()))
        source.path.write_bytes(self.image)
        self.assert_capture_status("timeout", lambda: source.read(0))
        self.assertTrue(source.read(deadline()).id.endswith(":1"))

    def test_png_cli_and_stable_error_exit(self):
        path = self.root / "测试.png"
        path.write_bytes(self.image)
        run = self.run_cli("replay", path)
        self.assertEqual(run.returncode, 0, run.stderr)
        first, last = map(json.loads, run.stdout.splitlines())
        self.assertEqual(first["frame"]["height"], 1475)
        self.assertEqual(last, {"status": "end", "frames": 1})
        run = self.run_cli("replay", self.root / "missing.png")
        self.assertEqual(run.returncode, 2)
        self.assertEqual(json.loads(run.stdout)["status"], "missing_file")

    def test_adb_gates_never_invoke_runner(self):
        runner = Mock()
        self.assert_capture_status("permission_unknown", AdbSource("emulator-5554", runner=runner).open)
        source = AdbSource(None, True, runner=runner)
        source.open()
        self.assert_capture_status("selection_required", lambda: source.read(deadline()))
        runner.assert_not_called()

    def adb(self, listing, response):
        runner = Mock(side_effect=[subprocess.CompletedProcess([], 0, listing, b""), response])
        source = AdbSource("serial-1", True, runner=runner)
        self.addCleanup(source.close)
        source.open()
        return source, runner

    def test_adb_uses_only_read_commands_with_selected_serial(self):
        source, runner = self.adb(b"List of devices attached\nserial-1 device\nserial-2 device\n",
                                  subprocess.CompletedProcess([], 0, self.image, b""))
        self.assertEqual(source.read(deadline()).source_id, "adb:serial-1")
        self.assertEqual([call.args[0] for call in runner.call_args_list],
                         [["adb", "devices", "-l"], ["adb", "-s", "serial-1", "exec-out", "screencap", "-p"]])
        self.assertTrue(all(call.kwargs["timeout"] > 0 for call in runner.call_args_list))

    def test_adb_missing_offline_and_unauthorized(self):
        for state, expected in ((b"", "device_missing"), (b"serial-1 offline\n", "disconnected"),
                                (b"serial-1 unauthorized\n", "permission_unknown")):
            with self.subTest(state=state):
                source, runner = self.adb(state, None)
                self.assert_capture_status(expected, lambda: source.read(deadline()))
                self.assertEqual(runner.call_count, 1)

    def test_adb_transport_errors_and_png_statuses(self):
        for response, status in [
            (subprocess.TimeoutExpired("adb", 0.1), "timeout"),
            (subprocess.CompletedProcess([], 1, b"", b"error: device disconnected"), "disconnected"),
            (subprocess.CompletedProcess([], 1, b"", b"error: more than one device/emulator"), "multiple_devices"),
            (subprocess.CompletedProcess([], 0, b"bad PNG", b""), "decode_failed"),
            (subprocess.CompletedProcess([], 0, png((9, 16)), b""), "unsupported_size"),
        ]:
            with self.subTest(status=status):
                source, _ = self.adb(b"serial-1 device\n", response)
                self.assert_capture_status(status, lambda: source.read(deadline()))
                source.close()
                self.assert_capture_status("not_open", lambda: source.read(deadline()))

    def test_adb_missing_binary_and_timeout_recovery(self):
        runner = Mock(side_effect=[FileNotFoundError(), subprocess.TimeoutExpired("adb", 0.1),
                                   subprocess.CompletedProcess([], 0, b"serial-1 device\n", b""),
                                   subprocess.CompletedProcess([], 0, self.image, b""),
                                   subprocess.CompletedProcess([], 0, b"", b"")])
        source = AdbSource("serial-1", True, runner=runner)
        source.open()
        self.assert_capture_status("adb_unavailable", lambda: source.read(deadline()))
        self.assert_capture_status("timeout", lambda: source.read(deadline()))
        self.assertEqual(source.read(deadline()).width, 831)
        self.assert_capture_status("disconnected", lambda: source.read(deadline()))

    def test_rules_preserve_unknown_and_reject_invalid_config(self):
        rules = load_rules()
        self.assertEqual(rules["ante_scope"], "dealt_players")
        self.assertEqual(rules["rake"]["rate_bps"], 300)
        self.assertEqual(rules["rake"]["hand_cap"], 18)
        for key in ("eligibility", "basis", "rounding", "allocation"):
            self.assertEqual(rules["rake"][key], "unknown")
        self.assertIsNone(rules["classic_squid"]["initial_count"])
        self.assertEqual(rules["insurance_policy"], "unknown")
        invalid = copy.deepcopy(rules)
        invalid["seats"] = True
        with self.assertRaises(ValueError):
            validate_rules(invalid)
        invalid = copy.deepcopy(rules)
        invalid["rake"]["rounding"] = "guess"
        with self.assertRaises(ValueError):
            validate_rules(invalid)

    def database(self, name, normalized=False):
        path = self.root / name
        with closing(sqlite3.connect(path)) as db, db:
            db.executescript("""
                CREATE TABLE hands(id INTEGER);
                CREATE TABLE hand_players(player_name TEXT);
                CREATE TABLE actions(id INTEGER);
                INSERT INTO hands VALUES(1);
                INSERT INTO hand_players VALUES('Ada'),('Ada'),('Bo'),(NULL);
                INSERT INTO actions VALUES(1),(2);
            """)
            if normalized:
                db.executescript("CREATE TABLE players(id INTEGER); INSERT INTO players VALUES(1),(2),(3);")
        return path

    def test_read_only_sqlite_counts_use_documented_player_basis(self):
        for normalized in (True, False):
            path = self.database(f"case-{normalized}.sqlite", normalized)
            before = hash_file(path)
            result = audit_source(path)
            self.assertEqual(result["status"], "ok", result)
            self.assertEqual(result["integrity_check"], ["ok"])
            self.assertEqual(result["counts"], dict(hands=1, hand_players=4, actions=2,
                                                   players=3 if normalized else 2))
            self.assertEqual(result["sha256_after"], before)
            self.assertEqual(hash_file(path), before)
            expected = "COUNT(*) FROM players" if normalized else "COUNT(DISTINCT player_name)"
            self.assertTrue(any(expected in query for query in result["sql"]))

    def test_zip_local_isolation_and_hash_before_after(self):
        source = self.database("source.sqlite")
        path = self.root / "some.zip"
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.write(source, "project/poker_source.db")
        before = hash_file(path)
        result = audit([path])
        self.assertEqual(result["structural_audit"], "ok")
        self.assertEqual(result["data_audit"], "incomplete")
        self.assertEqual(result["hand_rule_verification"], "incomplete")
        self.assertEqual(result["sources"][0]["databases"][0]["counts"]["players"], 2)
        self.assertEqual(result["sources"][0]["databases"][0]["sha256"], hash_file(source))
        self.assertEqual(result["sources"][0]["sha256_after"], before)
        self.assertEqual(hash_file(path), before)
        self.assertFalse((self.root / "project").exists())

    def test_bad_zip_and_missing_original_produce_no_counts(self):
        path = self.root / "broken.zip"
        path.write_bytes(b"not a zip")
        result = audit([path], self.root / "original.zip")
        self.assertEqual(result["structural_audit"], "incomplete")
        self.assertEqual(result["sources"][0]["status"], "invalid_zip")
        self.assertNotIn("counts", result["sources"][0])
        self.assertEqual(result["original_upload"]["status"], "missing_file")

    def test_zip_path_traversal_size_and_missing_members(self):
        path = self.root / "input.zip"
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("../escape.sqlite", b"x")
        self.assertEqual(audit_source(path)["status"], "unsafe_zip_member")
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("readme.txt", "no database")
        self.assertEqual(audit_source(path, expect_backup=True)["status"], "missing_zip_members")
        from unittest.mock import patch
        with patch("poker_ai_pro.audit.MAX_MEMBER", 1):
            self.assertEqual(audit_source(path)["status"], "zip_limit_exceeded")

    def test_corrupt_member_and_unknown_sqlite_schema(self):
        path = self.root / "bad-member.zip"
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("broken.sqlite", b"not a database")
        with zipfile.ZipFile(path) as archive:
            offset = archive.getinfo("broken.sqlite").header_offset + 30 + len("broken.sqlite")
        data = bytearray(path.read_bytes())
        data[offset] ^= 1
        path.write_bytes(data)
        self.assertEqual(audit_source(path)["status"], "invalid_zip")
        db_path = self.root / "unknown.sqlite"
        with closing(sqlite3.connect(db_path)) as conn:
            conn.execute("CREATE TABLE unrelated(id INTEGER)")
        result = audit_source(db_path)
        self.assertEqual(result["status"], "unsupported_schema")
        self.assertNotIn("counts", result)

    def test_sqlite_sidecar_is_reported_without_reading_stale_data(self):
        path = self.database("one.sqlite")
        Path(str(path) + "-wal").write_bytes(b"pending")
        result = audit_source(path)
        self.assertEqual(result["status"], "sqlite_sidecar_present")
        self.assertNotIn("counts", result)
        self.assertTrue(result["bytes_unchanged"])
