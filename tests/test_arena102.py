from unittest import TestCase
from poker_ai_pro.arena102 import kuhn,paired,engine,always,play


def never(*args):
    return 0.


cards=("As","Ah","Ks","Kh","2h","3s","4d","9c","Ts")
rolls=(.1,.9)


class Arena(TestCase):
    def test_equilibrium(self):
        check=kuhn()
        self.assertEqual(check["exact"],"-1/18")
        self.assertLess(check["gap"],1e-9)

    def test_chip_accounting(self):
        self.assertEqual(play(never,always,cards,rolls),(-6,6,0))
        self.assertEqual(play(always,never,cards,rolls),(9,-9,0))
        self.assertEqual(play(always,always,cards,rolls),(60,-63,3))
        self.assertEqual(play(always,always,cards,rolls,4),(40,-42,2))
        self.assertEqual(play(always,always,cards,rolls,6,500),(2985,-3003,18))
        tie=cards[:4]+("2s","3s","4s","5s","6s")
        self.assertEqual(play(always,always,tie,rolls),(-2,-1,3))

    def test_duplicate_seats_cancel(self):
        a=paired(pairs=24)
        self.assertEqual(a["normal95"],[0.,0.])
        self.assertEqual(a["independent_pairs"],72)
        self.assertEqual(a["hands"],144)
        for row in a["net_chips"]:
            self.assertEqual(row["left"],row["right"])
            self.assertEqual(row["left"]+row["right"]+row["fees"],0)

    def test_exchange_and_reproducibility(self):
        a=paired(engine,always,pairs=32)
        b=paired(always,engine,pairs=32)
        self.assertEqual(a,paired(engine,always,pairs=32))
        self.assertEqual(a['difference_bb_per_hand'],-b['difference_bb_per_hand'])
        self.assertEqual(a['paired_se'],b['paired_se'])
        for x,y in zip(a["net_chips"],b["net_chips"]):
            self.assertEqual(x["deal_sha256"],y["deal_sha256"])
            self.assertEqual(x["left"],y["right"])

    def test_bad_evidence(self):
        for invalid in [(1,1),(-1,2),(9,),(True,2)]:
            with self.assertRaises(ValueError):
                paired(seeds=invalid,pairs=4)
        with self.assertRaises(ValueError):
            play(always,never,cards[:8]+cards[:1],rolls)
        with self.assertRaises(ValueError):
            play(lambda *a:float("nan"),always,cards,rolls)
