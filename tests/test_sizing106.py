"""Boundary sizes tested against public chip arithmetic and real engine rows."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from poker_ai_pro.base73 import run
from poker_ai_pro.sizing106 import expand
from poker_ai_pro.verify81 import verify
from tests.spots55 import _build, table


def scene(street,short):
    actions = dict(preflop=[(1,18),(2,18),(3,18)],flop=[(2,0),(3,0),(1,0)],
                   turn=[(2,0),(3,0),(1,0)])
    actions[street] = [(1,18)] if street=="preflop" else [(2,12)]
    return _build("sizing106",3,2 if street=="preflop" else 3,street,actions,
                  {1:99} if short else {})


def acceptance106():
    # 3/6 blinds. Seat 1 pays ante 3, then commits 18 preflop.
    # A full raise repeats the increase (18-6 before flop, 12-0 after).
    checked = []
    for street in ("preflop","flop","turn","river"):
        for short in (False,True):
            record = scene(street,short)
            before = street=="preflop"
            cap = 99-3-(0 if before else 18)
            minimum = 18+(18-6) if before else 12+12
            target = cap if short else minimum
            q = run(record,refine=False,samples=16,seed=106)
            with patch("poker_ai_pro.sizing106.expand",side_effect=lambda p,*args:p):
                old = run(record,refine=False,samples=16,seed=106)
            def rows(result):
                return {(row["action"],row["target"]):row["total_ev"] for row in result["actions"]}
            initial,expanded = rows(old),rows(q)
            if expanded.keys()-initial.keys()!={("RAISE",target)} or not initial.items()<=expanded.items():
                raise AssertionError("Old EV changed or incorrect additional boundary")
            if verify(q,snapshot=record["input_snapshot"])["status"]!="verified":
                raise AssertionError("Unverified new candidate")
            checked.append((street,target,len(initial)))
    return dict(cases=len(checked),preserved=sum(n for _,_,n in checked),new=len(checked),
                added=[(street,target) for street,target,_ in checked])


class Sizing106(TestCase):
    def test_all_four_streets(self):
        self.assertEqual(acceptance106()["new"],8)

    def test_blinds_and_free_checks_do_not_trigger_min_raise(self):
        for street in ("preflop","flop","turn","river"):
            q = run(table(3,street),refine=False,samples=4)
            self.assertNotIn("sizing106",q["baseline"]["plan"])

    def test_multiple_caps_off_grid_folded_stacks_and_idempotent_result(self):
        rule = dict(action_type="BET",min_amount=6,max_amount=200,step=3)
        initial = dict(active={1,2,3,4,5},remaining={1:200,2:63,3:24,4:91,5:600,6:120},
                       committed=dict.fromkeys(range(1,7),0),high=0,raises=0)
        plan = dict(targets=[21,45,99])
        before = deepcopy((initial,plan))
        result = expand(plan,rule,initial,1)
        self.assertEqual((initial,plan),before)
        self.assertEqual(result["targets"],[21,45,63,99])
        self.assertEqual(result["sizing106"]["reason"],"short_stack_cap")
        self.assertEqual(expand(result,rule,initial,1),result)
        self.assertIsNone(expand(plan,None,initial,1).get("sizing106"))

    def test_existing_aggressive_sizes_close_to_minimum_unchanged(self):
        rule = dict(action_type="RAISE",min_amount=24,max_amount=200,step=1)
        initial = dict(active={1,2},remaining={1:200,2:200},committed={1:0,2:12},
                       high=12,raises=1)
        for targets in ([],[24],[35,80]):
            plan = dict(targets=targets)
            self.assertEqual(expand(plan,rule,initial,1),plan)
        initial["remaining"][2]=5
        self.assertEqual(expand(dict(targets=[24]),rule,initial,1),dict(targets=[24]))

    def test_grouped_replay_and_policy_include_extra_size(self):
        r = scene("turn",True)
        q = run(r,refine=False,samples=400,seed=106)
        self.assertIn(("RAISE",78),[(a["action"],a["target"]) for a in q["actions"]])
        self.assertEqual(len(q["actions"]),len(q["baseline"]["payoff"]))
        self.assertEqual(verify(q,snapshot=r["input_snapshot"])["status"],"verified")
