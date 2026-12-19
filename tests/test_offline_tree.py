import json
from pathlib import Path
from unittest import TestCase

from poker_ai_pro.g54_offline_tree import betting_round, evaluate
from poker_ai_pro.g54_preflop_approx import payout
from poker_ai_pro.g54.poker_math.settlement import layer_pots


class OfflineTreeTest(TestCase):
    def test_short_all_in_side_pot_and_refund(self):
        initial = dict(order=(1,2,3,4),active={1,2,3,4},pending={1,2,3,4},
                       remaining={1:100,2:55,3:100,4:100},committed=dict.fromkeys(range(1,5),0),
                       acted={},high=0,last_full=10,raises=0,callers=0,facing=None)
        seen = []
        # Bet 50, short raise to 55, calls, then the funded fourth seat raises 45 more.
        def response(seat,due,call,minimum,*_):
            seen.append((seat,minimum))
            if seat==2:
                return "RAISE",55
            if seat==4:
                return "RAISE",100
            if seat==1:
                return "FOLD",50
            return "CALL",call
        active,wagers,actions,_,refund = betting_round(initial,dict.fromkeys(range(1,5),0),
                                                       ("BET",50),response)
        self.assertEqual([seat for seat,_,_ in actions],[1,2,3,4,1,3])
        self.assertEqual(seen[0],(2,55))
        self.assertEqual(wagers,{1:50,2:55,3:100,4:100})
        self.assertEqual(refund,0)
        pots=layer_pots(dict.fromkeys(range(1,5),0),wagers,active)
        self.assertEqual([(pot.gross,pot.eligible) for pot in pots],
                         [(200,(2,3,4)),(15,(2,3,4)),(90,(3,4))])
        # Seat 2 has the highest rank but cannot win the 90-chip side pot.
        self.assertEqual(payout(pots,(6,0,2),{2:3,3:2,4:1},1,3)-100,-12)

    def test_short_raise_does_not_reopen_but_excess_is_refunded(self):
        initial = dict(order=(1,2,3),active={1,2,3},pending={1,2,3},
                       remaining={1:100,2:55,3:100},committed=dict.fromkeys(range(1,4),0),
                       acted={},high=0,last_full=10,raises=0,callers=0,facing=None)
        def response(seat,due,call,minimum,*_):
            if seat==2:
                return "RAISE",55
            if seat==1:
                self.assertIsNone(minimum)
            return "FOLD",0
        active,wagers,_,_,refund=betting_round(initial,dict.fromkeys(range(1,4),0),("BET",50),response)
        self.assertEqual((active,wagers,refund),({2},{1:50,2:50,3:0},5))

    def test_river_model_and_time_boundary(self):
        data=json.loads(Path(__file__).with_name("offline_solver_fixture.json").read_bytes())
        record=data["river"]
        replay=record["input_snapshot"]["replay"]
        replay["game"]="standard"
        result=evaluate(record,samples=20)
        self.assertEqual(result["street"],"river")
        self.assertIsNone(result["recommendation"])
        self.assertTrue(all(row["squid_ev"]==0 for row in result["actions"]))
        self.assertTrue(any(step["action"]=="bet" for seat in result["ranges"].values() for step in seat["route"]))
        replay["panel_route"][-1]["evidence"]="2:2:synthetic"
        with self.assertRaisesRegex(ValueError,"beyond"):
            evaluate(record,samples=1)
