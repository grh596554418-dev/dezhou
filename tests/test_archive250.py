from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from poker_ai_pro import archive250 as store, batch115, console120


class TrainingArchive250(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)/"离线 训练"
        self.folder = self.root/"center135"/"demo"
        self.folder.mkdir(parents=True)

    def start(self,rules="fixed"):
        return store.session(self.root,self.folder,dict(rules=rules),engine="test")

    def test_old_records_are_only_read_and_indexed_once(self):
        old = self.folder/"cycle-000001"/"complete.json"
        old.parent.mkdir()
        batch115.publish(old,dict(normal={}))
        saved = old.read_bytes(),old.stat().st_mtime_ns
        (self.folder/"broken.json").write_text("{}",encoding="utf8")
        before = store.catalog(self.root)
        after = store.catalog(self.root)
        self.assertEqual((before["added"],after["added"],after["invalid"],after["total"]),(1,0,1,1))
        self.assertEqual(saved,(old.read_bytes(),old.stat().st_mtime_ns))
        self.assertEqual(after["sessions"],[])

    def test_cross_version_resume_and_new_engine(self):
        with self.start() as entry:
            self.assertEqual(store.catalog(self.root)["sessions"][0]["status"],"running")
            entry.finish("paused")
        with patch.object(store,"LIVE_PANEL_VERSION",store.LIVE_PANEL_VERSION+1):
            with self.start() as entry:
                entry.finish("completed")
        with self.start("new") as entry:
            entry.finish("completed")
        newer,resume,old = store.catalog(self.root)["sessions"]
        self.assertIsNone(newer["resumed_from"])
        self.assertEqual(resume["resumed_from"],old["id"])
        self.assertNotEqual(old["training_version"],resume["training_version"])
        self.assertTrue(old["ended"])

    def test_hard_exit_preserves_published_checkpoint(self):
        script = """import os,sys
from pathlib import Path
from poker_ai_pro import archive250 as store,batch115
root = Path(sys.argv[1])
folder = root/'center135'/'demo'
with store.session(root,folder,dict(rules='fixed'),engine='test'):
    batch115.publish(folder/'complete.json',dict(normal={}))
    os._exit(17)
"""
        child = subprocess.run([sys.executable,"-B","-X","utf8","-c",script,str(self.root)],
                               cwd=Path(__file__).resolve().parents[1],timeout=30)
        self.assertEqual(child.returncode,17)
        prior = store.catalog(self.root)
        self.assertEqual(prior["sessions"][0]["status"],"interrupted")
        self.assertIsNone(prior["sessions"][0]["ended"])
        with self.start() as entry:
            entry.finish("completed")
        current = store.catalog(self.root)
        self.assertEqual(current["total"],1)
        self.assertEqual(current["sessions"][0]["resumed_from"],prior["sessions"][0]["id"])

    def test_controls_keep_existing_marker(self):
        marker = self.root/"center135"/"STOP"
        with redirect_stdout(StringIO()):
            for command in ("pause","stop"):
                self.assertEqual(console120.main([command,"--root",str(self.root)]),0)
                with self.start() as entry:
                    entry.finish("stopped")
                expected = "paused" if command=="pause" else "stopped"
                self.assertEqual(store.catalog(self.root)["sessions"][0]["status"],expected)
                store.control(self.root,"continue")
                self.assertFalse(marker.exists())
        marker.write_bytes(b"manual")
        with self.assertRaises(ValueError):
            store.control(self.root,"continue")
        self.assertEqual(marker.read_bytes(),b"manual")

    def test_foreign_database_not_modified(self):
        path = self.root/store.DATABASE
        db = sqlite3.connect(path)
        db.execute("CREATE TABLE real_history(id INTEGER)")
        db.close()
        original = path.read_bytes()
        with self.assertRaises(ValueError):
            store.catalog(self.root)
        self.assertEqual(path.read_bytes(),original)
