from unittest import TestCase
from unittest.mock import patch

from poker_ai_pro.base73 import run
from poker_ai_pro.g54_offline_tree import payout
from poker_ai_pro.offline_review.independent155 import settle, rebuild
from poker_ai_pro.offline_review.unified69 import estimate
from tests.test_sidepots154 import record
from tests.test_squid79 import closed


class Independent(TestCase):
    def test_dead_money_odd_chip_refund(self):
        initial=dict(active={1,2,3,4},committed=dict.fromkeys(range(1,5),0))
        actions=[(1,"BET",10),(2,"CALL",10),(3,"CALL",10),(4,"CALL",10)]
        extra=[(4,[(2,"BET",40),(3,"CALL",20),(4,"FOLD",0)])]
        paid,live,returned=rebuild(initial,initial["committed"],actions,extra)
        self.assertEqual((paid,live,returned),({1:10,2:30,3:30,4:10},{1,2,3},20))
        awards,layers=settle(paid,live,9,6,[2,3,4,1],{1:9,2:9,3:4})
        self.assertEqual(awards,{1:23,2:64,3:0,4:0})
        self.assertEqual([x[:2] for x in layers],[(49,2),(40,0)])

    def test_selected_sides_and_corruption(self):
        r=record()
        q=run(r,samples=24,refine=False)
        ev=estimate(q,lambda _:"",require_verified=True,snapshot=r["input_snapshot"])["ev95"]
        self.assertIn("独立验算",ev["detail"])
        self.assertGreater(ev["independent155"]["side"],0)
        with patch("poker_ai_pro.g54_offline_tree.payout",lambda *a,**k:payout(*a,**k)+1):
            with self.assertRaisesRegex(ArithmeticError,"独立验算"):
                run(r,samples=24,refine=False)

    def test_exact_and_blocked(self):
        for win in (True,False):
            q=run(closed(win))
            self.assertEqual(q["independent155"],dict(scope="river",combos=990,verified=True))
        bad=closed(True)
        bad["input_snapshot"]["state"]["squid_owners"]=None
        self.assertNotIn("independent155",run(bad))

