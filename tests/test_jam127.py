from poker_ai_pro import jam127, engine121
from poker_ai_pro.hand112 import play
from poker_ai_pro.table111 import deal
from tempfile import TemporaryDirectory
from unittest import TestCase
from poker_ai_pro import training121
from poker_ai_pro.quality125 import spots


def report(seed=303,seat=7,squid=False):
    with TemporaryDirectory() as ledger:
        return training121.run(seed,1,samples=4,seat=seat,ledger=ledger,squid=squid,max_hands=2)


class Jam(TestCase):
    def test_joint_response_accounting(self):
        r=jam127.analyze(report(),limit=1,draws=10)
        self.assertEqual(r["status"],"ok")
        for scenario in r["cases"][0]["scenarios"]:
            self.assertAlmostEqual(sum(scenario[k] for k in ("all_fold","one_call","multi_call","existing_only")),1.)
        m=jam127.tilt((.5,.2,.3),1.25)
        self.assertAlmostEqual(sum(m),1)
        self.assertAlmostEqual(m[1]/m[2],2/3)

    def test_real_engine_isolation(self):
        views=[]
        def passive(v):
            views.append(v)
            return ("CALL" if v.due else "CHECK",v.call)
        play(deal(1),passive)
        log=[]
        for x in (1.,1.25,1.):
            engine121.policy(experiment={"jam_odds":x},log=log,samples=16)(views[0])
        self.assertEqual(log[0],log[-1])
        self.assertGreater(log[1]["experiment_adjustments"],0)
        self.assertNotEqual(log[0]["actions"][-1],log[1]["actions"][-1])
        with self.assertRaises(ValueError):
            engine121.policy(experiment={"jam_odds":True})

    def test_actual_preflop_shoves_take_priority_without_looking_at_results(self):
        r=report(303)
        r["units"].extend(report(304)["units"])
        expected=jam127.analyze(r,limit=1,draws=3)
        self.assertEqual(expected["cases"][0]["actual"][0],"ALL_IN")
        self.assertEqual(expected["cases"][0]["seed"],304)
        for unit in r["units"]:
            unit["games"][0]["chips"]=-900
        self.assertEqual(jam127.analyze(r,limit=1,draws=3),expected)
