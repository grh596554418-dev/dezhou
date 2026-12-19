from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from poker_ai_pro import archive123 as a


class Archive123(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_concurrent_shared_ledger_and_old_manifests(self):
        ledger = self.root/"holdout119"
        a.search118.reserve(ledger,"train",19,300,None)
        a.batch.run(2000000,1,root=self.root/"runs",workers=1)
        with ThreadPoolExecutor(4) as pool:
            seeds = list(pool.map(lambda _:a.claim(2,root=self.root),range(8)))
        self.assertEqual(sorted(seeds),list(range(2000001,2000017,2)))
        with self.assertRaises(ValueError):
            a.search118.reserve(ledger,"holdout",seeds[0],seeds[0]+1,"x")
        seed = a.claim(3,root=self.root,role="holdout",identity="y")
        a.search118.reserve(ledger,"holdout",seed,seed+3,"y")
        with self.assertRaises(ValueError):
            a.search118.reserve(ledger,"train",seed,seed+1,None)

    def test_interruption_and_resume_both_paths(self):
        def cancel(*_):
            raise KeyboardInterrupt
        for kind in ("light","engine"):
            folder = a.prepare(kind,2,root=self.root,samples=8)
            with self.assertRaises(KeyboardInterrupt):
                a.execute(folder,progress=cancel)
            self.assertFalse((folder/"result.json").exists())
            with a.exclusive(folder):
                with self.assertRaises(RuntimeError):
                    a.execute(folder)
            data = a.execute(folder)
            self.assertEqual(data,a.execute(folder))

    def test_invalid_archive(self):
        path = a.prepare("light",1,root=self.root)
        with patch.object(a.training121,"_rules",return_value="new"):
            with self.assertRaises(ValueError):
                a.execute(path)
        with self.assertRaises(ValueError):
            a.claim(1,root=self.root,role="holdout")
