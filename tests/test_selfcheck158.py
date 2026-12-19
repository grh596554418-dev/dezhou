from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import json

from poker_ai_pro.offline_review import archive82,quality156,selfcheck158 as check


class Selfcheck158(TestCase):
    def test_installed_smoke(self):
        result = check.check(expect_version=check.LIVE_PANEL_VERSION)
        self.assertTrue(result["ok"],check.describe(result))
        self.assertEqual([c["status"] for c in result["checks"]],["pass"]*9+["skipped"])

    def test_bad_version_and_anonymous_failure(self):
        buffer = StringIO()
        with patch.object(check,"engine",side_effect=ValueError("secret")), redirect_stdout(buffer):
            self.assertEqual(check.main(["--expect-version","-1","--json"]),1)
        self.assertNotIn("secret",buffer.getvalue())
        result = json.loads(buffer.getvalue())
        self.assertFalse(result["ok"])
        self.assertEqual(sum(row["status"]=="fail" for row in result["checks"]),2)

    def test_while_playing(self):
        with patch.object(check,"engine") as fake:
            result = check.check(simulate=False)
            fake.assert_not_called()
        self.assertEqual(result["checks"][-2]["status"],"skipped")

    def test_seal_and_frames(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            video = folder/"video.mp4"
            video.write_bytes(b"hash fixture only")
            frames = folder/"frames.jsonl"
            names = [dict(raw="private",name="private",manual=False)]*9
            frames.write_text(json.dumps([42,names])+"\n",encoding="utf8")
            state = dict(version=82,sealed=True,total=1,video_sha256=archive82.hash_file(video),
                         frames_sha256=archive82.hash_file(frames),first_ns=42,last_ns=42)
            archive82.save(video,state)
            self.assertNotIn("private",check.recording(folder))
            issues = folder/"errors136.jsonl"
            issues.write_text(json.dumps(dict(schema=136,reasons=["rules"],recorded_frame=1)),encoding="utf8")
            with self.assertRaises(ValueError):
                check.recording(folder)
            issues.write_text("",encoding="utf8")
            frames.write_bytes(b"altered")
            with self.assertRaises(ValueError):
                check.recording(folder)

    def test_history_stats(self):
        with TemporaryDirectory() as temp:
            path = Path(temp)/"profile148.jsonl"
            path.write_text(json.dumps(dict(schema=148,usage=dict(included=7,changes=2),name="private")),encoding="utf8")
            data = quality156.scan(temp)
            self.assertEqual(data["stats"],dict(history_used=1,history_switched=1))
            self.assertNotIn("private",quality156.describe(data))
