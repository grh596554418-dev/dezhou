from unittest import TestCase
from poker_ai_pro.base73 import run
from poker_ai_pro.offline_review.unified69 import estimate
from tests.spots55 import table, _build
from tests.test_squid79 import closed


def evaluate(record,**opts):
    q=run(record,**opts)
    return estimate(q,lambda _:"",require_verified=True,snapshot=record["input_snapshot"])["ev95"]


class Postflop(TestCase):
    def test_turn_all_candidates_include_paired_intervals(self):
        ev=evaluate(table(3,"turn"),refine=False,samples=400,sampling_risk=True)
        rows=ev["candidates"]
        item=ev["postflop153"]
        self.assertEqual(len(item["comparisons"]),len(rows)-1)
        self.assertEqual(item["physical_columns"],3)
        self.assertTrue(any(r["paired_interval"] for r in item["comparisons"]))
        for r in item["comparisons"]:
            self.assertAlmostEqual(r["total"],r["chip"]+r["squid"])
            self.assertAlmostEqual(r["total"],rows[r["index"]]["total_ev"]-rows[item["reference"]]["total_ev"])

    def test_exact_river_and_flop_price(self):
        ev=evaluate(closed(False))
        comparison=ev["postflop153"]["comparisons"][0]
        self.assertIsNone(comparison["paired_interval"])
        self.assertIsNone(comparison["model_bounds"])
        r=_build("price153",3,3,"flop",dict(preflop=[(1,6),(2,6),(3,6)],flop=[(2,24)]))
        ev=evaluate(r,refine=False,samples=8)
        self.assertEqual(ev["postflop153"]["plan"],"CALL")
        self.assertIn("翻牌专项",ev["detail"])
        self.assertNotIn("postflop153",evaluate(table(3,"preflop"),refine=False,samples=5))
