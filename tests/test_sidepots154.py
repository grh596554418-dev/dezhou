from unittest import TestCase
from unittest.mock import patch
from poker_ai_pro.offline_review.unified69 import estimate
from poker_ai_pro.base73 import run
from tests.spots55 import _build


def record():
    return _build("side154",4,2,"flop",dict(preflop=[(4,18),(1,18),(2,18),(3,18)]),
                  {4:21,1:120,2:180,3:90})


class SidePots(TestCase):
    def test_multistreet_paths_layers_and_hero_eligibility(self):
        r=record()
        q=run(r,samples=24,refine=False)
        decision=estimate(q,lambda _:"",require_verified=True,snapshot=r["input_snapshot"])
        audit=decision["ev95"]["sidepots154"]
        self.assertIn("多人边池",decision["ev95"]["detail"])
        self.assertTrue(any(row["counts"].get("river",0) for row in audit["rows"]))
        for r,item in zip(q["actions"],audit["rows"]):
            c=item["counts"]
            self.assertEqual(c.get("side",0),r["trace"]["side_pot_paths"])
            self.assertLessEqual(c.get("eligible_net",0),c.get("side_gross",0)-c.get("side_rake",0))
            if item["example"]:
                layers=item["example"]["layers"]
                self.assertEqual(layers[0]["gross"],84)
                self.assertTrue(all(4 not in x["eligible"] for x in layers[1:]))
                self.assertEqual(sum(x["rake"] for x in layers),min(18,3*sum(x["gross"] for x in layers)//100))

    def test_no_rng_or_action_changes(self):
        q=run(record(),samples=24,refine=False)
        with patch("poker_ai_pro.offline_review.sidepots154.Tracker.observe"):
            other=run(record(),samples=24,refine=False)
        self.assertEqual(q["actions"],other["actions"])
        self.assertEqual(q["baseline"]["payoff"],other["baseline"]["payoff"])
