"""Independent fixtures for the closed all-in decision audit."""
from unittest import TestCase
from unittest.mock import patch

from accept64 import cases
from poker_ai_pro.base73 import run
from poker_ai_pro.verify81 import verify
from tests.spots55 import _build


def close(n=2, hero_stack=33):
    return _build("closed107",n,n,"preflop",
                  dict(preflop=[(s,60) for s in range(1,n)]),
                  {**dict.fromkeys(range(1,n),63),n:hero_stack})


def squid():
    line = [(4,60)]+[(s,None) for s in (5,6,7,8,9,1,2)]
    r = _build("fish107",9,3,"preflop",dict(preflop=line),{4:63,3:63})
    snap = r["input_snapshot"]
    snap["replay"]["game"] = "classic-squid"
    snap["state"].update(squid_remaining=6,squid_owners=["present"]*2+["absent"]*7)
    return r


class ClosedCall107(TestCase):
    def test_short_call_excludes_overhang_and_previous_blind(self):
        a = run(close(), refine=False, samples=80)["call107"]
        self.assertEqual((a["cost"],a["uncalled_return"]), (24,30))
        self.assertEqual((a["contestable_gross"],a["contestable_rake"]), (66,1))
        self.assertEqual(a["chip_break_even_share"],24/65)
        self.assertAlmostEqual(a["expected_net_share"]*65-24,a["chip_delta"])

    def test_side_pot_is_not_a_prize_for_short_stack(self):
        a = run(close(3),refine=False,samples=80)["call107"]
        self.assertEqual(a["layers"], [dict(gross=99,rake=4,eligible=True),
                                       dict(gross=60,rake=0,eligible=False)])
        self.assertEqual(a["contestable_net"],95)
        self.assertEqual(a["chip_break_even_share"],24/95)

    def test_squid_is_separate_and_diagnostics_have_no_strategy_effects(self):
        record = squid()
        q = run(record,refine=False,samples=400)
        self.assertEqual(verify(q,snapshot=record["input_snapshot"])["status"],"verified")
        a = q.pop("call107")
        with patch("poker_ai_pro.call107.closed",return_value=False):
            self.assertEqual(q,run(record,refine=False,samples=400))
        row = q["actions"][1]
        self.assertEqual(a["total_delta"],row["total_ev"])
        self.assertNotEqual(a["squid_delta"],0)
        self.assertAlmostEqual(a["chip_delta"]+a["squid_delta"],a["total_delta"])
        self.assertEqual(a["groups"],20)
        self.assertEqual(a["mc95_interval"],[a["total_delta"]+s*row["mc95"] for s in (-1,1)])
        self.assertEqual(len(a["scenarios"]),9)
        self.assertAlmostEqual(sum(s["dual_weight"] for s in a["scenarios"]),1.)
        self.assertAlmostEqual(a["dual_delta"],a["scenario_bounds"][0])
        self.assertEqual([s["delta"] for s in a["scenarios"]],q["baseline"]["payoff"][1])

    def test_exact_river_uses_net_share_not_win_frequency(self):
        for name,record in list(cases())[:2]:
            a = run(record)["call107"]
            self.assertEqual(a["enumerated_combos"],990)
            self.assertNotIn("mc95_interval",a)
            self.assertEqual(a["chip_break_even_share"],82/194)
            self.assertEqual(a["expected_net_share"],1 if name=="win" else .5)
            self.assertEqual(a["total_delta"],112 if name=="win" else 15)

    def test_no_inference_on_open_or_blocked_spots(self):
        pending = _build("pending107",3,2,"preflop",dict(preflop=[(1,60)]),{1:63,2:33})
        short = _build("short107",2,2,"preflop",dict(preflop=[(1,60)]),{1:303,2:33})
        unknown = squid()
        unknown["input_snapshot"]["state"]["squid_owners"] = None
        for record in (pending,short,unknown):
            self.assertNotIn("call107",run(record,refine=False,samples=20))
        self.assertNotIn("mc95_interval",run(close(),refine=False,samples=1)["call107"])
