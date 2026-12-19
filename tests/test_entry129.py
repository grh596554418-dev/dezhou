from poker_ai_pro import entry129
from tempfile import TemporaryDirectory
from unittest import TestCase
from poker_ai_pro import training121
from poker_ai_pro.quality125 import spots


def report(seed=303,seat=7,squid=False):
    with TemporaryDirectory() as ledger:
        return training121.run(seed,1,samples=4,seat=seat,ledger=ledger,squid=squid,max_hands=2)


class Entry(TestCase):
    def test_first_decision_and_executable_new_sizes(self):
        q=entry129.analyze(report(),draws=4)
        self.assertEqual(q["status"],"ok")
        self.assertEqual(len(q["cases"]),1)
        case=q["cases"][0]
        self.assertEqual([e["added"] for e in case["sizes"]],[20,59])
        self.assertIn(["RAISE",59],[r["move"] for r in case["rows"]])
        self.assertEqual(q["evidence"]["groups"][0]["vpip"],1.)

    def test_live_engine_size_matches_report(self):
        from poker_ai_pro.hand112 import play
        from poker_ai_pro.table111 import deal
        from poker_ai_pro.engine121 import policy
        log=[]
        bot=policy(experiment={"preflop":"narrow"},samples=4,log=log)
        play(deal(303),lambda v:bot(v) if not v.history else ("CALL" if v.due else "CHECK",v.call))
        self.assertEqual(log[0]["sizing121"]["added"],20)
