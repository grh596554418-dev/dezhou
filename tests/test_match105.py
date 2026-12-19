"""Three live players, one all-in and a folded deep stack with dead money."""
from unittest import TestCase
from unittest.mock import patch

from poker_ai_pro import base73, match105
from poker_ai_pro.continuation73 import continue_streets
from poker_ai_pro.g54_offline_tree import betting_round
from poker_ai_pro.g54.poker_math.settlement import layer_pots
from tests.spots55 import _build


def trial(chips, shown=3, roll=.2, bet=30):
    return continue_streets({1,2,3},{1:20,2:20,3:10,4:20},order=[1,2,3,4],
        capacity={1:20+bet,2:20+chips,3:10,4:2000},positions={},
        board=("2s","7h","Kd","9c","3s"),shown=shown,
        holes={1:("Ks","Kc"),2:("7c","5d")},ante=12,bb=6,
        rolls={k:[0.,roll,.9,.9] for k in (3,4,5)},play=betting_round,unified_response=True)


class EffectivePostflop(TestCase):
    def test_dead_stack_counterexample_all_streets(self):
        def uncapped(seat, live, commits, stacks, due, minimum):
            return stacks[seat], minimum

        for shown in (0,3,4):
            with patch.object(match105,"depth",uncapped):
                # Old behavior changed the closing call with 470 unreachable chips.
                self.assertEqual(trial(500,shown)[2][0][1][-1],(2,"CALL",30))
                self.assertEqual(trial(30,shown)[2][0][1][-1],(2,"FOLD",0))
            for i in range(101):
                roll=(i+.5)/101
                self.assertEqual(trial(500,shown,roll),trial(30,shown,roll))

    def test_shorter_than_one_blind_returns_excess_and_keeps_dead_money(self):
        live,paid,trace,_,refund=trial(4,roll=0,bet=500)
        self.assertEqual(trace,[(4,[(1,"BET",6),(2,"CALL",4)])])
        self.assertEqual(refund,2)
        pots=layer_pots(dict.fromkeys(paid,3),paid,live,merge=True)
        self.assertEqual([(p.gross,p.eligible) for p in pots],
                         [(4*10+12,(1,2,3)),(10+2*14,(1,2))])

    def test_effective_jam_must_still_make_a_full_raise(self):
        live,paid,trace,_,refund=trial(500,roll=0,bet=90)
        self.assertEqual(trace,[(4,[(1,"BET",62),(2,"RAISE",124),(1,"CALL",90)])])
        self.assertEqual(refund,34)
        self.assertEqual(paid,{1:110,2:110,3:10,4:20})
        self.assertEqual(live,{1,2,3})

    def test_recompute_after_fold_or_allin(self):
        commits={1:30,2:12,3:15,4:0}
        stacks={1:0,2:500,3:60,4:900}
        for live,expected in [({1,2,3,4},(500,60)),({1,2,3},(63,60)),({1,2},(18,None))]:
            self.assertEqual(match105.depth(2,live,commits,stacks,18,60),expected)

    def test_baseline_uses_depth_on_current_street(self):
        rec=_build("v105",3,2,"flop",dict(preflop=[(1,6),(2,6),(3,6)]),
                   {1:1500,2:100,3:200})
        result=base73.run(rec,refine=False,samples=8)
        self.assertTrue(any(row["trace"].get("effective_postflop_responses105")
                            for row in result["actions"]))
