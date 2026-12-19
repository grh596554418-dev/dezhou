from copy import deepcopy
from random import Random
from unittest.mock import patch
from poker_ai_pro import counter126 as c
from tempfile import TemporaryDirectory
from unittest import TestCase
from poker_ai_pro import training121
from poker_ai_pro.quality125 import spots


def report(seed=303,seat=7,squid=False):
    with TemporaryDirectory() as ledger:
        return training121.run(seed,1,samples=4,seat=seat,ledger=ledger,squid=squid,max_hands=2)


class Independent(TestCase):
    def test_no_future_cards_or_solver_dependency(self):
        r=report()
        s=next(spots(r))
        d=c.sample(s,Random(9))
        self.assertEqual(d.holes[6],s["hero_cards"])
        altered=deepcopy(r)
        g=altered["units"][0]["games"][0]
        g["board"]=["not a card"]*5
        g["chips"]=12345
        with patch("poker_ai_pro.base73.run",side_effect=AssertionError):
            a=c.analyze(r,limit=1,draws=6)
            self.assertEqual(a,c.analyze(altered,limit=1,draws=6))
        self.assertEqual(a["status"],"ok")
        item=a["cases"][0]
        self.assertAlmostEqual(item["ess"],6)
        for row in item["rows"]:
            self.assertAlmostEqual(row["chip_delta_bb"]+row["squid_delta_bb"],row["delta_bb"])

    def test_action_likelihood_and_hash_rejection(self):
        r=report(seat=1)
        s=next(spots(r))
        out=c.evaluate(s,draws=9)
        self.assertLess(out["ess"],9)
        self.assertGreater(out["ess"],1)
        s["row"]["input_sha256"]="wrong"
        self.assertEqual(c.analyze(r,limit=1,draws=2)["status"],"partial")

    def test_order_invariance_and_low_sample(self):
        s=next(spots(report(squid=True)))
        a=c.evaluate(s,draws=1)
        b=c.evaluate(s,draws=1,candidates=c.moves(s)[::-1])
        self.assertEqual(a["rows"],b["rows"][::-1])
        self.assertIsNone(a["rows"][0]["paired_se_bb"])
        self.assertEqual(a["uncertainty"],"unavailable")
