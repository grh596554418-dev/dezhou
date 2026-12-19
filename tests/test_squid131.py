from poker_ai_pro import squid131
from tempfile import TemporaryDirectory
from unittest import TestCase
from poker_ai_pro import training121
from poker_ai_pro.quality125 import spots


def report(seed=303,seat=7,squid=False):
    with TemporaryDirectory() as ledger:
        return training121.run(seed,1,samples=4,seat=seat,ledger=ledger,squid=squid,max_hands=2)


class Late(TestCase):
    def test_open_and_standard_modes(self):
        self.assertEqual(squid131.analyze(report(),draws=3)["status"],"no_cases")
        result=squid131.analyze(report(squid=True),draws=4,limit=1)
        self.assertEqual(result["status"],"ok")
        case=result["cases"][0]
        self.assertEqual(case["neutral_transfer_bb"],0)
        self.assertEqual(case["hero_award_delta_bb"],6)

    def test_last_award_pressure_and_verified_engine(self):
        from poker_ai_pro.hand112 import play
        from poker_ai_pro.table111 import deal
        from poker_ai_pro.engine121 import policy
        from dataclasses import asdict
        d=deal(1)
        held=(1,2,3,4,5,6,9)
        self.assertEqual(squid131.pressure(held,7,.8),.8)
        self.assertEqual(squid131.pressure(held,6,.8),1)
        self.assertEqual(squid131.pressure(held[:5],7,.8),1)
        log=[]
        bot=policy(holders=held,samples=4,log=log)
        def choose(v):
            if v.seat==7:
                return bot(v)
            return ("CALL" if v.due else "CHECK"),v.call
        r=play(d,choose)
        game=dict(events=[asdict(e) for e in r.events],log=log,hand=0,button=d.button,
                  holders=list(held),hero_cards=d.holes[6],board=r.board)
        data=dict(units=[dict(recipe="baseline",seed=1,seat=7,games=[game])])
        item=squid131.analyze(data,draws=4,limit=1)["cases"][0]
        self.assertEqual((item["hero_award_delta_bb"],item["rival_award_delta_bb"]),(27,-27))
        self.assertEqual(len(item["scenarios"]),3)
        self.assertTrue(all(x["verification"]=="verified" for x in item["scenarios"]))
