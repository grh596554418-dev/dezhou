"""Policy comparisons and scope isolation for an ordinary HU ten-BB open jam."""
from unittest import TestCase

from poker_ai_pro import arena102,arena109,short109
from poker_ai_pro.base73 import run
from poker_ai_pro.pf_ranges import COMBOS,hand_class
from poker_ai_pro.verify81 import verify
from tests.spots55 import _build


class Short109(TestCase):
    def test_independent_two_seat_replay_matches_sparse_comparison(self):
        seeds = (2,13)  # exercise actual changes for all five styles
        summary = arena109.compare(seeds,pairs=128)
        for name,cut in arena109.STYLES.items():
            self.assertGreater(summary["styles"][name]["changed"],0)
            def opponent(position,hand,bb,depth):
                return float(arena109.pushes(hand,cut)) if position=="BTN/SB" else .25
            def replay(policy):
                result = arena102.paired(policy,opponent,seeds=seeds,pairs=128)
                return result["net_chips"]
            old,new = replay(arena102.engine),replay(arena109.candidate)
            for before,after,expected in zip(old,new,summary["by_seed"]):
                self.assertEqual(before["deal_sha256"],expected["deal_sha256"])
                self.assertEqual(after["left"]-before["left"],expected["counts"][name][1])

    def test_all_physical_combos_only_declared_hands_change(self):
        changed = set()
        for h in COMBOS:
            old,new = arena109.calls(h,6)
            self.assertEqual((old,new),arena109.calls(h,4))
            self.assertTrue(0<=old<=new<=1)
            if old!=new:
                changed.add(hand_class(h))
                self.assertEqual(new,.90)
        self.assertEqual(changed,{"TT","JJ","QQ","KK","AKs","AKo","AQs","AQo"})

    def test_scope_guards(self):
        standard = dict(game="standard",dealt=2,bb=6,ante=3,position="BB",due=54,
                        call=60,minimum=None,active=2,callers=0,raises=1,total=72,
                        last=True,all_in=True)
        self.assertTrue(short109.eligible(**standard))
        for key,wrong in dict(game="classic-squid",dealt=3,bb=8,ante=2,position="SB",
                              due=48,call=66,minimum=100,active=3,callers=1,raises=2,
                              total=73,last=False,all_in=False).items():
            self.assertFalse(short109.eligible(**dict(standard,**{key:wrong})))

    def test_real_big_blind_plan_and_no_depth_leak(self):
        for chips in (57,63,69):
            rec = _build("bb",2,2,"preflop",dict(preflop=[(1,chips-3)]),{1:chips,2:chips})
            result = run(rec,refine=False,samples=16)
            plan = result["baseline"]["plan"]
            self.assertEqual("short109" in plan,chips==63)
            if chips==63:
                self.assertEqual(plan["mass"],{"fold":.1,"passive":.9,"raise":0.})
                self.assertAlmostEqual(plan["price76"]["prior_continue"],.9)
            self.assertEqual(verify(result,snapshot=rec["input_snapshot"])["status"],"verified")

    def test_rollout_effect_only_on_the_jam(self):
        rec = _build("sb",2,1,"preflop",{}, {1:63,2:63})
        result = run(rec,refine=False,samples=400,seed=109)
        marked = [row["action"] for row in result["actions"] if row["trace"].get("short109_adjusted")]
        self.assertEqual(marked,["ALL_IN"])
        self.assertEqual(verify(result,snapshot=rec["input_snapshot"])["status"],"verified")

    def test_invalid_seeds_and_inconclusive_panels(self):
        for seeds in ((1,1),(2,),(-1,3),(True,4)):
            with self.assertRaises(ValueError):
                arena109.compare(seeds,pairs=2)
        self.assertFalse(arena109.compare((3,4),pairs=2)["passed"])
