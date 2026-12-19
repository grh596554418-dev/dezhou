import json
from unittest import TestCase

from poker_ai_pro import batch115, engine121, evidence251, scenarios254 as drills


class Scenarios254(TestCase):
    def test_mixed_coverage_and_engine_boundary(self):
        rows = [drills.generate(254,i) for i in range(len(drills.MIXED))]
        labels = [r["labels"] for r in rows]
        self.assertEqual({r["scenario"] for r in labels},set(drills.SCENARIOS))
        self.assertEqual({r["position"] for r in labels[:8]},set(drills.OPEN))
        self.assertEqual({r["depth"] for r in labels},set(drills.DEPTHS))
        self.assertEqual({r["remaining"] for r in labels},{"1","2","3+"})
        self.assertEqual(len({(r["hero_fish"],r["opponent_fish"]) for r in labels}),4)
        for r in rows:
            v = drills.view(json.loads(json.dumps(r)))
            t = r["target"]
            self.assertEqual(len(v.history),t["seq"]-1)
            self.assertEqual(len(v.history),len(t["history"]))
            self.assertEqual(list(v.board),t["before"]["board"])
            self.assertFalse(set(("seed","settlement","kind","action","target"))&t.keys())
            self.assertTrue(all("hand" not in e and "before" not in e for e in t["history"]))
            snap = engine121.snapshot(v,r["holders"])["input_snapshot"]
            self.assertEqual(snap["state"]["hero_cards"],list(v.hand))
            self.assertEqual(snap["state"]["pot"],t["before"]["pot"])
            self.assertEqual(r["liability_bb"],48)
            label = r["labels"]
            kind = label["scenario"]
            for values,key in ((drills.TEXTURES,"texture"),(drills.STRENGTH,"strength"),(drills.POTS,"pot")):
                if kind in values:
                    self.assertEqual(label[key],kind)
            if kind in drills.RIVER:
                self.assertEqual(v.street,"river")
                self.assertEqual(bool(v.due),kind=="river_catch")
                self.assertEqual(label["strength"],dict(zip(drills.RIVER,("strong","medium","air")))[kind])
            if kind=="contest":
                self.assertGreaterEqual(len(set(v.active)-set(r["holders"])),3)
            if kind=="high_stakes":
                self.assertGreater(v.pot,100*v.bb)

    def test_preflop_actions_and_raised_pots(self):
        for kind,raises in (("3bet",1),("4bet",2),("5bet",3),("blind_defense",1),
                            ("isolate",0),("multi_call",1),("vs_all_in",1)):
            row = drills.generate(8,0,scenario=kind,squid=False,bb=4)
            self.assertIsNone(row["holders"])
            v = drills.view(row)
            self.assertEqual(v.raises,raises)
            self.assertGreater(v.due,0)
            if kind=="vs_all_in":
                self.assertEqual(v.stacks[row["opponent"]-1],0)
            if kind in ("multi_call","isolate"):
                self.assertEqual(v.callers,2)
            if kind in ("3bet","4bet","5bet"):
                self.assertIsNotNone(v.minimum)
                self.assertEqual(row["evidence251"]["actions"][len(v.history)]["kind"],"RAISE")

    def test_random_replay_and_tampering(self):
        for i in range(10):
            row = drills.generate(1,i,scenario="random")
            self.assertEqual(row,drills.generate(1,i,scenario="random"))
            self.assertTrue(drills.verify(row))
            self.assertEqual(evidence251.verify(row["evidence251"])["status"],"verified")
        row["target"]["history"].append(dict(hand=["As","Ad"]))
        del row["digest"]
        row["digest"] = batch115._digest(row)
        self.assertFalse(drills.verify(row))
        with self.assertRaises(ValueError):
            drills.generate(1,0,scenario="invalid")
