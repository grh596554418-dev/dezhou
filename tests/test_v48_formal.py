import json
import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from poker_ai_pro.offline_review import panel


class Formal(unittest.TestCase):
    def test_both_flags(self):
        with patch.object(panel.tk, "Tk", side_effect=RuntimeError("parsed")):
            with self.assertRaisesRegex(RuntimeError, "parsed"):
                panel.main(["--ldplayer","--ldplayer-training","--g54-bundle","test.json"])

    def test_auto_and_explicit(self):
        args = SimpleNamespace(blinds="3/6", game="classic-squid")
        with TemporaryDirectory() as folder:
            path = Path(folder)/"bundle.json"
            with patch.object(panel, "TRAINING_BUNDLE", path):
                self.assertIsNone(panel.training_engine(args)[0].strategy)
                config = dict(data_class="RESEARCH", strategy_db="fixture.db",
                              decisions=[dict(source_sha256="test", frame=1)])
                path.write_text(json.dumps(config))
                self.assertIsNone(panel.training_engine(args)[0].strategy)
                config["data_class"]="VERIFIED"
                path.write_text(json.dumps(config))
                self.assertIsNone(panel.training_engine(args)[0].strategy)
                db = path.with_name("fixture.db")
                self.assertFalse(db.exists())
                with closing(sqlite3.connect(db)) as c:
                    c.execute("create table nodes(key_hash,key_json,package,package_hash,raw,config,conversion_log)")
                    c.execute("insert into nodes default values")
                    c.commit()
                self.assertIsNone(panel.training_engine(args)[0].strategy)
                args.g54_bundle = path
                self.assertIsNone(panel.training_engine(args)[0].strategy)
                path.write_text("invalid")
                self.assertIsNone(panel.training_engine(args)[0].strategy)

    def test_only_final_eligible(self):
        final = dict(decision_status="DECISION_READY", risk_status="FORMAL_ELIGIBLE",
                     data_class="VERIFIED", strategy_quality="EXACT_SOLVER",
                     recommended_action="CALL",recommended_amount={"target_amount":30})
        result = dict(final_decision=final,selected_action="CALL",selected_amount=30)
        self.assertEqual(panel.formal_label(result),"正式策略 | 跟注到 30")
        for key,value in dict(decision_status="CONFIDENCE_BELOW_MINIMUM",risk_status="FORMAL_BLOCKED",
                              data_class="RESEARCH",strategy_quality="UNKNOWN").items():
            self.assertIsNone(panel.formal_label(dict(result,final_decision=dict(final,**{key:value}))))
        self.assertIsNone(panel.formal_label(dict(result,selected_amount=40)))
        self.assertIsNone(panel.formal_label({}))
