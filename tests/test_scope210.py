from copy import deepcopy
from types import SimpleNamespace
from unittest import TestCase

from poker_ai_pro import base73
from poker_ai_pro.g54.model_scope210 import describe
from poker_ai_pro.g54.p1_engine import Rejected
from poker_ai_pro.history.store import ensure_player
from tests.spots55 import table
from tests.test_tree77 import history_db


class Scope210(TestCase):
    def setUp(self):
        self.record = table(3,"preflop")
        self.db = history_db(self.record)
        self.addCleanup(self.db.close)
        cutoff = self.record["input_snapshot"]["replay"]["timestamp"]
        self.snap = SimpleNamespace(db=self.db,cutoff=cutoff,metadata=lambda:{})

    def calculate(self,r):
        return base73.run(r,history_db="memory",profile_snapshot=self.snap,
                          samples=12,refine=False)

    def test_same_legal_spot_without_optional_identity_and_without_required_money(self):
        full = self.calculate(self.record)
        anonymous = deepcopy(self.record)
        replay = anonymous["input_snapshot"]["replay"]
        replay.pop("reviewed_player_ids")
        replay.pop("history_evidence",None)
        blind = self.calculate(anonymous)
        self.assertEqual(full["model_scope210"]["scope"],"mixed")
        self.assertEqual(blind["model_scope210"]["scope"],"generic")
        self.assertEqual(blind["model_scope210"]["seats"]["2"]["reason"],"identity_missing")
        self.assertEqual(full["status"],blind["status"])
        self.assertEqual(full["prefix"],blind["prefix"])
        self.assertTrue(blind["actions"])
        original = anonymous["input_snapshot"]["state"]["pot"]
        for unsafe in (None,original+1):
            anonymous["input_snapshot"]["state"]["pot"] = unsafe
            with self.assertRaises(Rejected):
                self.calculate(anonymous)

    def test_no_eligible_history_is_not_an_identity_failure(self):
        self.db.execute("PRAGMA query_only=OFF")
        player = ensure_player(self.db,"wepoker","New participant")
        self.db.commit()
        self.db.execute("PRAGMA query_only=ON")
        self.record["input_snapshot"]["replay"]["reviewed_player_ids"]={"2":player}
        result = self.calculate(self.record)
        self.assertEqual(result["model_scope210"]["seats"]["2"],
                         dict(mode="generic",reason="no_comparable_samples"))
        self.assertTrue(result["actions"])
        self.assertFalse(result["ranges"][2]["calibrated_models"])

    def test_unrun_engine_does_not_claim_a_fallback(self):
        scope = describe({"2":dict(status="IDENTITY_UNCONFIRMED")}, set())
        self.assertEqual(scope["scope"],"not_run")
        self.assertEqual(scope["generic"],0)
