from dataclasses import replace
import json
from unittest import TestCase
from unittest.mock import patch

from poker_ai_pro import base73, engine121
from poker_ai_pro.hand112 import play
from poker_ai_pro.offline_review.unified69 import ranked
from poker_ai_pro.table111 import deal


def views(d):
    output=[]
    def passive(v):
        output.append(v)
        return ("CALL" if v.due else "CHECK"),v.call
    play(d,passive)
    return output


class EnginePolicy(TestCase):
    def test_both_games_all_streets_with_verified_ranking(self):
        for bb,holders in ((6,None),(4,(2,4))):
            log=[]
            bot=engine121.policy(holders=holders,samples=5,seed=7,log=log)
            for v in views(deal(18,2,bb=bb))[::9]:
                choice=bot(v)
                evidence=log[-1]
                self.assertEqual(evidence["verification"],"verified")
                self.assertEqual((evidence["precision"],evidence["samples"]),("fixed",5))
                self.assertEqual(evidence["holders"],holders)
                self.assertEqual(choice,(evidence["action"],evidence["target"]))
                self.assertEqual(len(evidence["input_sha256"]),64)
                self.assertTrue(all(r["squid_ev"] is not None for r in evidence["actions"]))
            self.assertEqual([r["street"] for r in log],["preflop","flop","turn","river"])
            json.dumps(log,allow_nan=False)

    def test_hidden_cards_and_seed_cannot_change_prefix(self):
        d=deal(55)
        hands=list(d.holes)
        hands[0],hands[1]=hands[1],hands[0]
        other=replace(d,holes=tuple(hands),seed=12345678,board=d.board[:3]+d.board[3:][::-1])
        v,w=views(d)[9],views(other)[9]
        record=engine121.snapshot(v)
        self.assertEqual(record,engine121.snapshot(w))
        self.assertNotIn("seed",json.dumps(record))
        self.assertEqual(record["input_snapshot"]["state"]["visible_cards"],list(v.board))
        logs=[]
        bot=engine121.policy(samples=3,log=logs)
        self.assertEqual(bot(v),bot(w))
        self.assertEqual(*logs)

    def test_interleaving_grid_and_unchanged_baseline(self):
        v=views(deal(1))[0]
        q=base73.run(engine121.snapshot(v),refine=False,samples=8,seed=121)
        lead=ranked(q)[1][0]
        log=[]
        base=engine121.policy(samples=8,log=log)
        self.assertEqual(base(v),(lead["action"],lead["target"]))
        for recipe,expected in (("narrow",20),("wide",59)):
            engine121.policy(recipe=recipe,samples=8,log=log)(v)
            audit=log[-1]["sizing121"]
            self.assertEqual(audit["added"],expected)
            targets={r["target"] for r in log[-1]["actions"] if r["action"]=="RAISE"}
            self.assertTrue(set(audit["original"]+[expected])<=targets)
        base(v)
        self.assertEqual(log[0],log[-1])

    def test_real_adaptive_closed_river(self):
        log=[]
        bot=engine121.policy(samples=None,log=log)
        def choose(v):
            if v.seat not in (8,9):
                return "FOLD",0
            if v.street=="river":
                return ("ALL_IN",v.ceiling) if v.seat==9 else bot(v)
            return ("CALL" if v.due else "CHECK"),v.call
        with patch.object(base73,"run",wraps=base73.run) as call:
            play(deal(73),choose)
        self.assertEqual(call.call_args.kwargs,{"seed":121})
        self.assertEqual((log[0]["precision"],log[0]["samples"]),("adaptive",0))
        self.assertEqual(log[0]["enumerated_combos"],990)

    def test_blocked_and_numerical_errors_have_no_fallback(self):
        v=views(deal(27))[0]
        log=[]
        bot=engine121.policy(samples=4,log=log)
        for failure in [dict(side_effect=ValueError("bad solver")),
                        dict(return_value=dict(baseline=dict(level="blocked"),actions=[]))]:
            with patch.object(base73,"run",**failure), self.assertRaises(engine121.EngineError):
                bot(v)
            self.assertEqual(log[-1]["status"],"blocked")
            self.assertNotIn("action",log[-1])
        with self.assertRaises(engine121.EngineError):
            bot(replace(v,pot=v.pot-1))
        for options in [dict(recipe="unknown"),dict(samples=True),dict(holders=(1,1)),
                        dict(holders=tuple(range(1,9))),dict(holders=(0,))]:
            with self.assertRaises(ValueError):
                engine121.policy(**options)

    def test_matchable_cap_and_no_increase(self):
        plan={"targets":[12,20]}
        rule={"min_amount":12,"max_amount":300,"step":1}
        initial=dict(high=6,committed={1:0,2:6,3:2},remaining={1:300,2:27,3:400},active={1,2})
        result=engine121.expand_root(plan,rule,initial,1,36,"wide")
        self.assertEqual(result["targets"],[12,20,33])
        self.assertEqual(plan["targets"],[12,20])
        self.assertIsNone(engine121.expand_root(plan,None,initial,1,36,"wide")["sizing121"]["added"])
