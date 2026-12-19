from poker_ai_pro import river130
from tempfile import TemporaryDirectory
from unittest import TestCase
from poker_ai_pro import training121
from poker_ai_pro.quality125 import spots


def report(seed=303,seat=7,squid=False):
    with TemporaryDirectory() as ledger:
        return training121.run(seed,1,samples=4,seat=seat,ledger=ledger,squid=squid,max_hands=2)


class River(TestCase):
    def test_visible_prefix_comparison(self):
        result=river130.analyze(report(322),draws=5)
        self.assertEqual(result["status"],"ok")
        self.assertTrue(result["cases"])
        self.assertEqual({r["street"] for r in result["cases"]},{"flop","turn"})
        self.assertTrue(any(r["wagers"] for r in result["cases"]))

    def test_real_river_independent_of_flop(self):
        from poker_ai_pro.hand112 import play
        from poker_ai_pro.table111 import deal
        from poker_ai_pro.engine121 import policy
        captured=[]
        def passive(v):
            if not v.history or v.seat==9:
                captured.append(v)
            return ("CALL" if v.due else "CHECK",v.call)
        play(deal(1),passive)
        log=[]
        bot=policy(samples=4,experiment={"postflop":"narrow","river":"wide"},log=log)
        for v in captured[-3:]:
            bot(v)
        self.assertEqual([e["sizing121"]["recipe"] for e in log],["narrow","narrow","wide"])
