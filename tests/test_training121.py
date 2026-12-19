import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from poker_ai_pro import training121 as t


class EngineTraining121(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.ledger = self.root/"seeds"

    def test_rules_cover_solver_bytes_and_normalize_windows(self):
        path = self.root/"nested"/"solver.py"
        path.parent.mkdir()
        with patch.object(t,"package_roots",[self.root]):
            path.write_bytes(b"one\r\ntwo")
            first = t._rules()
            path.write_bytes(b"one\ntwo")
            self.assertEqual(first,t._rules())
            path.write_bytes(b"two\none")
            self.assertNotEqual(first,t._rules())

    def test_real_engine_rotation_and_private_deal_independent_sampling(self):
        result = t.run(0,9,seat=3,samples=8,ledger=self.ledger)
        self.assertEqual(result["actual_hands"],9)
        self.assertEqual({u["button"] for u in result["units"]},set(range(1,10)))
        self.assertGreater(result["decisions"],0)
        for u in result["units"]:
            game = u["games"][0]
            self.assertEqual(u["net"],game["net_by_seat"][2])
            self.assertEqual(sum(game["net_by_seat"]),-u["rake"])
            self.assertIsNone(game["holders"])
            self.assertEqual(len(game["log"]),sum(e["seat"]==3 for e in game["events"]))
            for entry in game["log"]:
                self.assertEqual((entry["seat"],entry["verification"]),(3,"verified"))
                self.assertTrue(entry["actions"])
        first = result["units"][0]["games"][0]
        other = t.run(380,1,seat=3,samples=8,ledger=self.ledger)["units"][0]["games"][0]
        self.assertNotEqual(first["hero_cards"],other["hero_cards"])
        self.assertEqual(first["sampler"],other["sampler"])

    def test_paired_search_independent_disjoint_holdout_and_small_rejection(self):
        events = []
        train = t.search(0,1,samples=8,progress=lambda i,n:events.append((i,n)),ledger=self.ledger)
        self.assertEqual(events,[(i,9) for i in range(1,10)])
        for i in range(3):
            arms = train["units"][3*i:3*i+3]
            self.assertEqual({a["recipe"] for a in arms},set(t.engine121.RECIPES))
            for arm in arms:
                for k in ("seed","seat","button","others"):
                    self.assertEqual(arm[k],arms[0][k])
                for k in ("hero_cards","sampler","holders"):
                    self.assertEqual(arm["games"][0][k],arms[0]["games"][0][k])
        with self.assertRaises(ValueError):
            t.evaluate(train,2,1,ledger=self.ledger)
        q = t.evaluate(json.loads(json.dumps(train)),500,1,ledger=self.ledger)
        self.assertFalse(q["accepted"])
        self.assertTrue({"fixed_precision","insufficient_pairs","insufficient_training"}<=set(q["reasons"]))
        self.assertFalse({s for p in q["pools"] for s in p}&{s for p in train["pools"] for s in p})
        with self.assertRaises(ValueError):
            t.run(501,1,samples=8,ledger=self.ledger)
        with self.assertRaises(ValueError):
            t.evaluate(dict(train,candidate="forged"),550,1,ledger=self.ledger)
        with patch.object(t,"_rules",return_value="other"):
            with self.assertRaises(ValueError):
                t.evaluate(train,550,1,ledger=self.ledger)

    def test_squid_checkpoint_resumes_from_last_completed_hand(self):
        folder = self.root/"checkpoint"
        kwargs = dict(squid=True,samples=8,checkpoint=folder,ledger=self.ledger)
        original = t._game
        def interrupted(*args):
            if args[3]==2:
                raise KeyboardInterrupt
            return original(*args)
        with patch.object(t,"_game",side_effect=interrupted),self.assertRaises(KeyboardInterrupt):
            t.run(101,1,**kwargs)
        with patch.object(t,"_game",wraps=original) as compute:
            q = t.run(101,1,**kwargs)
            self.assertEqual(compute.call_args_list[0].args[3],2)
        unit = q["units"][0]
        self.assertTrue(unit["complete"])
        self.assertEqual(q["complete"],1)
        self.assertEqual(unit["net"],unit["chips"]+unit["transfers"])
        self.assertEqual(sum(unit["games"][-1]["payments_by_seat"]),0)
        self.assertEqual(len(unit["games"][-1]["after"]),8)
        for i,g in enumerate(unit["games"]):
            self.assertEqual(g["button"],1+(-i)%9)
            self.assertEqual(g["holders"],unit["games"][i-1]["after"] if i else [])
            self.assertTrue(all(e["holders"]==g["holders"] for e in g["log"]))
        with patch.object(t,"_game",side_effect=AssertionError("recomputed")):
            self.assertEqual(t.run(101,1,**kwargs),q)
        with self.assertRaises(ValueError):
            t.run(101,1,recipe="wide",**kwargs)

    def test_censored_round_never_counted(self):
        train = t.search(2,1,samples=8,squid=True,max_hands=1,ledger=self.ledger)
        self.assertFalse(train["training_complete"])
        self.assertTrue(all(u["net"] is None for u in train["units"]))
        holdout = t.evaluate(train,50,1,ledger=self.ledger)
        self.assertIn("incomplete_pairs",holdout["reasons"])
        self.assertIn("incomplete_training",holdout["reasons"])
        self.assertIsNone(holdout["mean_bb"])
        self.assertFalse(holdout["accepted"])

    def test_no_bot_fallback(self):
        with patch.object(t.engine121,"policy",side_effect=t.engine121.EngineError("test")):
            with self.assertRaises(t.engine121.EngineError):
                t.run(0,1,samples=8,ledger=self.ledger)
        with self.assertRaises(ValueError):
            t.run(0,1,samples=30001,ledger=self.ledger)
