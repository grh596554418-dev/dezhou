"""Temporary format-only fixture. No usable solver outputs or matchable frames."""
import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from poker_ai_pro.g54.strategy.sqlite_lookup import HAND_CLASSES,KEY_FIELDS,encode,digest
from poker_ai_pro.offline_review.panel import training_engine


class Preflight(unittest.TestCase):
    def test_integrity_and_context(self):
        with TemporaryDirectory() as tmp:
            file=Path(tmp)/"test.json"
            args=SimpleNamespace(g54_bundle=file,blinds="3/6",game="standard")
            key=dict(game_variant="NLHE",street="preflop",player_count=2,positions=["SB","BB"],
                     position="SB",stacks=[600,600],blinds=[3,6],antes=[3,3],rake_percent=3,
                     rake_cap=18,betting_tree=["fixture"],action_history=[],node_path=[],
                     solver_name="test",solver_version="test",strategy_version="test",data_class="VERIFIED")
            self.assertEqual(set(key),set(KEY_FIELDS))
            raw=b"local-test-only"
            h=digest(raw)
            order=[dict(action_id="Fold",street_total_chips=3,kind="fold")]
            body=encode(dict(key,schema_version=2,model_label="EXACT_SOLVER",source_file_hash=h,
                 artifacts=dict(raw_config_sha256=h,conversion_log_sha256=h),action_ids=["Fold"],
                 action_order=order,action_frequency_layout="HAND_MAJOR",action_frequencies=[[1]]*169,
                 hand_classes=sorted(HAND_CLASSES),matrix_dimensions=dict(hands=169,actions=1),
                 per_hand_ev=None,ev_status="UNKNOWN"))
            checksum=digest(body)
            evidence=dict(source="local-test-only",source_sha256=h,review_status="VERIFIED")
            ev=dict(sizes={},settlement=evidence,trees={"test":1})
            ev["model"]=dict(evidence,tree_sha256=digest(encode(ev)),package_hash=checksum,data_class="VERIFIED")
            ctx=dict(key,status="VERIFIED",source="test",squid_rules="NONE",config_sha256=h,action_order=order)
            rules=dict(status="VERIFIED",squid_rules="NONE",settlement_sha256=digest(encode(evidence)))
            eq=dict(strategy_package_hash=checksum,ranges={"2":{"baseline":dict(evidence,
                      kind="GTO_BASELINE_RANGE",source_type="VERIFIED")}})
            item=dict(source_sha256=h,frame=1,blinds=[3,6],game="standard",legal_rule_profile=rules,
                      strategy_context=ctx,equity_context=eq,ev_context=ev)
            config=dict(data_class="VERIFIED",strategy_db="temp.db",decisions=[item])
            file.write_bytes(encode(config))
            with closing(sqlite3.connect(Path(tmp)/"temp.db")) as db:
                db.execute("create table nodes(key_hash,key_json,package,package_hash,raw,config,conversion_log)")
                db.execute("insert into nodes values(?,?,?,?,?,?,?)",
                           (digest(encode(key)),encode(key),body,checksum,raw,raw,raw))
                db.commit()
                engine,msg=training_engine(args)
                self.assertIsNotNone(engine.strategy,msg)
                self.assertIn((h,1),engine.contexts)
                ev["trees"]["test"]=2
                file.write_bytes(encode(config))
                self.assertIsNone(training_engine(args)[0].strategy)
                ev["trees"]["test"]=1
                file.write_bytes(encode(config))
                db.execute("update nodes set raw=?", (b"corrupt",))
                db.commit()
                self.assertIsNone(training_engine(args)[0].strategy)
