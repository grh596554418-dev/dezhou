from pathlib import Path
from types import SimpleNamespace as NS
from tempfile import TemporaryDirectory
from unittest import TestCase
import json

from poker_ai_pro.offline_review import quality156 as q


class Quality156(TestCase):
    def test_missing_and_partial_files(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            self.assertIn("无法据此",q.describe(q.scan(root)))
            (root/"errors136.jsonl").write_bytes(b'{"schema":136,"reasons":["money_conflict"]}\n{')
            (root/"training_advice.jsonl").write_text(json.dumps(dict(decision=dict(status="ready"),
                ev95=dict(causes149=dict(high_risk=[0])),player="private")))
            audit = root/"audit141"
            audit.mkdir()
            q.batch115.publish(audit/"review-00000000.json",dict(event=dict(status="verified")))
            q.batch115.publish(audit/"reconciliation145.json",dict(confirmed=1,unmatched=2))
            result = q.scan(root)
            self.assertEqual(result["stats"],dict(issues=1,decisions=1,risk=1,ready=1,verified=1))
            self.assertEqual(sum(result["errors"].values()),1)
            self.assertNotIn("private",str(result))
            self.assertIn("未匹配 2",q.describe(result))

    def test_all_launch_options_and_current_status(self):
        panel = NS(args=NS(blinds="2/4",game="standard"),tracker=NS(rules139=dict(status="conflict")))
        text = q.setup(panel)
        self.assertIn("普通局，盲注 2/4",text)
        self.assertIn("冲突",text)
        for game in ("standard","classic-squid"):
            for blinds in ("2/4","3/6"):
                self.assertIn("--game "+game+" --blinds "+blinds,text)
