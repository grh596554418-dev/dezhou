from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from poker_ai_pro import batch115, console120, train135


class Center252(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.opts = dict(root=self.root,mode="dynamic",dynamic_rounds=1,scenario="short",
                         samples=5,pairs=1,max_hands=1,db=None,seconds=120,once=True)

    def test_dynamic_only_real_engine_with_separate_holdout(self):
        with patch.object(train135,"history",side_effect=AssertionError("unexpected database lookup")):
            result = train135.run(**dict(self.opts,db="auto"))
        self.assertTrue(result["complete"])
        self.assertEqual(set(result["tracks"]),{"dynamic"})
        row = result["tracks"]["dynamic"]
        self.assertEqual(row["hand_counts"],[0,1,1])
        self.assertEqual(result["actual_hands"],2)
        self.assertLessEqual(row["train"]["stop_seed"],row["holdout"]["seed"])
        reservations = [batch115.read(path) for path in sorted((self.root/"holdout119").glob("reservation-*.json"))]
        self.assertEqual([v["role"] for v in reservations],["train","holdout"])
        self.assertEqual(reservations[1]["identity"],row["holdout"]["training_digest"])
        story = Path(result["summary"]).read_text(encoding="utf-8-sig")
        self.assertIn("独立留出",story)
        self.assertIn("不足以证明策略改善",story)

    def test_mixed_resumes_from_dynamic_training_without_replaying_hands(self):
        def stop(message):
            if "动态经典鱿鱼 · 独立留出" in message:
                raise KeyboardInterrupt
        first = train135.run(**dict(self.opts,mode="mixed"),progress=stop)
        self.assertFalse(first["complete"])
        path = Path(first["directory"])/"cycle-000000"/"dynamic"/"train"
        hand, = path.glob("round-*/hand-*.json")
        before = hand.read_bytes(),hand.stat().st_mtime_ns
        self.assertEqual(first["tracks"]["normal"]["checkpoints"],0)
        final = train135.run(**dict(self.opts,mode="mixed"))
        self.assertTrue(final["complete"])
        self.assertEqual(set(final["tracks"]),{"dynamic","normal","squid"})
        self.assertEqual(first["directory"],final["directory"])
        self.assertEqual(before,(hand.read_bytes(),hand.stat().st_mtime_ns))
        for mode in ("normal","squid"):
            self.assertIn("evaluate",final["tracks"][mode])

    def test_controls_and_fingerprint(self):
        with patch.object(batch115,"home",return_value=self.root),redirect_stdout(StringIO()),patch(
                "builtins.input",side_effect=["13","0.1 dynamic","14","0"]),patch.object(
                console120,"execute") as run,patch("poker_ai_pro.dynamic167.prompt") as original:
            self.assertEqual(console120._menu(),0)
            self.assertEqual(run.call_args.args[0].mode,"dynamic")
            original.assert_called_once()
        with self.assertRaises(ValueError):
            train135.run(**dict(self.opts,dynamic_rounds=0))
        with self.assertRaises(ValueError):
            train135.run(**dict(self.opts,scenario="invalid"))
        opts = dict(self.opts,seconds=.0000001)
        self.assertNotEqual(train135.run(**opts)["directory"],
                            train135.run(**dict(opts,scenario="join"))["directory"])
