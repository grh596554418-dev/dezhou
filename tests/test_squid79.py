"""Joint main-pot trace, solver columns and exact river closure."""
import json
from unittest import TestCase
from unittest.mock import patch

from coverage73 import classic, small
from poker_ai_pro.base73 import Scenarios, run
from poker_ai_pro.g54.poker_math.squid_round import SquidRound
from poker_ai_pro.squid79 import summarize
from tests.spots55 import _build, table


def closed(royal):
    r = _build("closed79",9,1,"river",dict(
        preflop=[(s,None) for s in range(4,10)]+[(1,18),(2,18),(3,None)],
        flop=[(2,0),(1,0)],turn=[(2,0),(1,0)],river=[(2,78)]),{1:99,2:99})
    board,hero = ((["Th","Jh","Qh","7s","5d"],["Ah","Kh"]) if royal else
                  (["Th","Jh","Qh","Kh","Ah"],["As","Ks"]))
    r["input_snapshot"]["state"].update(visible_cards=board,hero_cards=hero,
        squid_remaining=1,squid_owners=["absent"]*2+["present"]*7)
    r["input_snapshot"]["replay"]["game"]="classic-squid"
    return r


class Squid79(TestCase):
    def test_main_pot_split_holder_and_original_check_reference(self):
        state = SquidRound(frozenset(range(3,10)),6)
        normal,free,bet = ("CHECK",0),("CHECK_FREE",0),("BET",36)
        engine = Scenarios([normal,free,bet],1,6,state.holders,True)
        for move,results in ((normal,[{1,3},{3},{1},{2}]),
                             (free,[{1,3},{3},{1},{1}]),(bet,[{2}]*4)):
            for winners in results:
                engine.observe(move,9 if move==bet else 0,winners,[1.,1.,1.])
        plans = [free,bet]
        matrix,_,_ = engine.finish(plans,normal)
        rows = [dict(action="CHECK",target=0,chip_ev=0,squid_ev=81,total_ev=81),
                dict(action="BET",target=36,chip_ev=9,squid_ev=-162,total_ev=-153)]
        summary = summarize(state,1,rows,plans,normal,engine.main_outcomes,4,payoff=matrix)
        self.assertEqual((summary["chip_lead"],summary["total_lead"],summary["lead_changed"]),(1,0,True))
        ref = summary["reference"]
        self.assertEqual((ref["plan"],ref["split"],ref["holder_win"]),("CHECK",.25,.25))
        self.assertEqual(ref["award"],[.25,.25]+[0.]*7)
        first,second = summary["rows"]
        self.assertEqual((first["plan"],first["action"]),("CHECK_FREE","CHECK"))
        self.assertEqual(first["hero_award"],.5)
        self.assertEqual(first["payer"][0],.25)
        self.assertEqual(first["break_even_extra"][0],81.)
        self.assertEqual(second["break_even_extra"],[0.]*3)
        self.assertEqual(second["payer"],[1.]*3)
        self.assertEqual(second["transfer"],[-288.]*3)
        self.assertEqual(summary["payer_swing"],324)
        self.assertTrue(summary["included_in_total"])
        rows[0]["squid_ev"] += 1
        with self.assertRaises(ArithmeticError):
            summarize(state,1,rows,plans,normal,engine.main_outcomes,4,payoff=matrix)

    def test_same_samples_as_solver_and_all_columns(self):
        for game in (classic("flop",4),small(classic("turn",3))):
            calls = []
            old = Scenarios.observe
            def record(self,move,chips,winners,likelihood):
                calls.append((move,tuple(winners)))
                return old(self,move,chips,winners,likelihood)
            with patch.object(Scenarios,"observe",record):
                q = run(game,refine=False,samples=31)
            summary = q["baseline"]["squid79"]
            self.assertEqual(summary["samples"],31)
            self.assertEqual(summary,json.loads(json.dumps(summary,allow_nan=False)))
            self.assertEqual(summary["remaining"],5)
            self.assertEqual(summary["holders"],[7,8,9])
            self.assertEqual(summary["speeds"],[1.,.5,2.])
            self.assertEqual(summary["payer_cost"],48*summary["bb"])
            for entry,row,payoff in zip(summary["rows"],q["actions"],q["baseline"]["payoff"],strict=True):
                plan=(entry["plan"],entry["target"])
                results=[w for m,w in calls if m==plan]
                self.assertEqual(len(results),31)
                self.assertEqual(entry["split"],sum(len(w)>1 for w in results)/31)
                for s,p in enumerate(entry["award"],1):
                    self.assertEqual(p,0. if s in summary["holders"] else results.count((s,))/31)
                self.assertAlmostEqual(sum(entry["award"])+entry["no_award"],1.)
                self.assertAlmostEqual(entry["delta"][0],row["squid_ev"])
                for j,x in enumerate(entry["delta"]):
                    self.assertAlmostEqual(x+row["chip_ev"],payoff[j])
                self.assertAlmostEqual(sum(entry["audit"]["transfer"]),0.)
                self.assertAlmostEqual(sum(entry["audit"]["payer"]),1.)

    def test_holder_cannot_win_a_second_squid_or_become_payer(self):
        record = classic("river",3)
        record["input_snapshot"]["state"]["squid_owners"] = ["absent","present"]+["absent"]*5+["present"]*2
        b = run(record,refine=False,samples=20)["baseline"]
        self.assertEqual(len(b["columns"]),3)
        summary = b["squid79"]
        self.assertTrue(summary["hero_holds"])
        for row in summary["rows"]:
            self.assertEqual(row["payer"],[0.]*3)
            self.assertEqual(row["transfer"],[36.]*3)
            self.assertEqual(row["delta"],[0.]*3)
            self.assertEqual(row["hero_award"],0.)

    def test_exact_river_split_or_sole_win_on_last_squid(self):
        for royal in (False,True):
            q = run(closed(royal))
            s = q["baseline"]["squid79"]
            self.assertEqual((s["samples"],s["enumerated_combos"]),(0,990))
            self.assertEqual(s["method"],"conditional_enumeration")
            fold,call = s["rows"]
            self.assertEqual(fold["payer"],[1.]*3)
            self.assertEqual(call["split"],0. if royal else 1.)
            self.assertEqual(call["hero_award"],1. if royal else 0.)
            self.assertEqual(call["delta"],[324.]*3 if royal else [162.,108.,216.])
            self.assertEqual(q["actions"][1]["squid_ev"],call["delta"][0])

    def test_never_invent_settlement(self):
        bad = classic("river",3)
        bad["input_snapshot"]["state"]["squid_remaining"]=1
        exact = closed(False)
        exact["input_snapshot"]["state"]["squid_owners"]=None
        for q in (run(bad,refine=False,samples=10),run(exact)):
            self.assertEqual(q["baseline"]["level"],"blocked")
            self.assertNotIn("squid79",q["baseline"])
            self.assertTrue(all(r["squid_ev"] is None for r in q["actions"]))
        self.assertNotIn("squid79",run(table(2,"river"),refine=False,samples=10)["baseline"])
