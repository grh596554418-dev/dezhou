from poker_ai_pro import ranges128
from tempfile import TemporaryDirectory
from unittest import TestCase
from poker_ai_pro import training121
from poker_ai_pro.quality125 import spots


def report(seed=303,seat=7,squid=False):
    with TemporaryDirectory() as ledger:
        return training121.run(seed,1,samples=4,seat=seat,ledger=ledger,squid=squid,max_hands=2)


class Calibration(TestCase):
    def test_probabilities_and_proper_scores(self):
        r=report(303)
        out=ranges128.analyze(r,draws=6)
        self.assertEqual(out["status"],"ok")
        self.assertEqual(len(out["evidence"]["scores"]),4)
        for case in out["cases"]:
            for p in case["predictions"]:
                self.assertAlmostEqual(sum(p["probabilities"]),1.)
                self.assertGreaterEqual(p["brier"],0)
                self.assertGreaterEqual(p["log_loss"],0)

    def test_support_and_power(self):
        weights={"folded":0,"low":2,"high":4}
        q=ranges128.reweight(weights,1.25)
        self.assertEqual(list(q),list(weights))
        self.assertEqual(q["folded"],0)
        self.assertAlmostEqual(q["high"]/q["low"],2**1.25)
        with self.assertRaises(ValueError):
            ranges128.reweight({"bad":-1},.8)
