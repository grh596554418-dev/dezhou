from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from poker_ai_pro import random124 as r


class Tables124(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ledger = self.root/"ledger"

    def test_random_layout_and_rotation(self):
        tables = [r.layout(i) for i in range(90)]
        self.assertEqual({t["button"] for t in tables[:9]},set(range(1,10)))
        self.assertEqual({s for t in tables for s in t["others"]},set(r.bots113.STYLES))
        self.assertEqual({t["stacks"][0]//6 for t in tables},set(r.DEPTHS))
        for i,t in enumerate(tables):
            self.assertEqual(t,r.layout(i))
            self.assertEqual(len(set(t["others"])),8)
            if "short_stack" in t["others"]:
                self.assertLessEqual(t["stacks"][1+t["others"].index("short_stack")],25*6)

    def test_verified_and_deterministic(self):
        for seed,bb in [(0,4),(1,6)]:
            opts = dict(bb=bb,samples=8,ledger=self.ledger)
            q = r.play(seed,**opts)
            self.assertEqual(q,r.play(seed,**opts))
            u = q["units"][0]
            g = u["games"][0]
            self.assertEqual(u["net"],g["net_by_seat"][0])
            self.assertEqual(sum(g["net_by_seat"]),-g["rake"])
            self.assertTrue(g["log"])
            self.assertTrue(all(x["verification"]=="verified" for x in g["log"]))

    def test_timed_round_resumes(self):
        folder = self.root/"cp"
        opts = dict(squid=True,samples=8,ledger=self.ledger,max_hands=3,checkpoint=folder)
        with self.assertRaises(TimeoutError):
            r.play(55,should_stop=lambda:(folder/"hand-0.json").exists(),**opts)
        with patch.object(r,"_game",wraps=r._game) as actual:
            q = r.play(55,**opts)
            self.assertEqual(actual.call_count,2)
        self.assertEqual(q["incomplete"],1)
        self.assertIsNone(q["mean_bb"])
        for i,g in enumerate(q["units"][0]["games"]):
            self.assertEqual(g["holders"],q["units"][0]["games"][i-1]["after"] if i else [])
            self.assertEqual(g["button"],1+(-(55+i))%9)
        with self.assertRaises(ValueError):
            r.play(55,stream=2,**opts)
