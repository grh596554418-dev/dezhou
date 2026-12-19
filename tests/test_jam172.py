"""Public action evidence and effective all-in price isolation."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from poker_ai_pro import base73, bots113, dynamic167, jam172, postprior70
from poker_ai_pro.offline_review.ranges import RouteAction
from poker_ai_pro.round162 import Round
from tests.spots55 import table


class Jam172(TestCase):
    def setUp(self):
        self.ctx = dict(due=6, call=6, minimum=12, stack=597, raises=0, bb=6)
        self.hands = (("As","Ad"),("2s","7c"),("Ts","Js"),("Ac","8h"))

    def test_sizing_is_public_when_evaluated_against_all_styles(self):
        # Incremental payment of 33 -> 6 + .75 * (30 + 6). Only the
        # configured tag has this size. Its probability varies by hand.
        event = RouteAction("preflop",2,"raise",33,30)
        tickets, weights = jam172.infer(2,"CO",3,(),[event],{0:self.ctx},self.hands)
        self.assertGreater(tickets[0],tickets[1])
        self.assertEqual([k for k,v in zip(bots113.STYLES,weights[self.hands[0]]) if v],["tag"])
        # Synthetic bot actions with an unrecognized size fall back cleanly.
        odd = RouteAction("preflop",2,"raise",127,30)
        self.assertIsNone(jam172.infer(2,"CO",3,(),[odd],{0:self.ctx},self.hands))
        self.assertIsNone(jam172.infer(3,"CO",3,(),[event],{0:self.ctx},self.hands))

    def test_no_board_leakage_into_flop_or_preflop(self):
        pre = RouteAction("preflop",2,"call",6,30)
        flop = RouteAction("flop",2,"check",None,42)
        ctx = {0:self.ctx,1:dict(self.ctx,due=0,call=0,stack=591)}
        def infer(board):
            return jam172.infer(2,"CO",3,board,[pre,flop],ctx,self.hands)
        prefix = ("Kd","3c","Qs")
        self.assertEqual(infer(prefix),infer(prefix+("6h","9s")))
        self.assertNotEqual(infer(prefix),infer(("4c","5c","7d")))

    def test_style_specific_likelihood_matches_passive_and_aggressive_draws(self):
        v = SimpleNamespace(board=(),hand=("As","8h"),position="CO",seat=2,history=(),
                             pot=30,ceiling=597,**self.ctx)
        for kind, debit in (("call",6),("raise",33)):
            action = RouteAction("preflop",2,kind,debit,30)
            fn = jam172._event(action,self.ctx,(),"CO",3)
            p = fn(v.hand)[tuple(bots113.STYLES).index("tag")]
            count = sum(bots113.make_bot("tag",seed=i,holders=(),open_players=3)(v)
                        == (kind.upper(),debit) for i in range(741720,745720))
            self.assertAlmostEqual(p,count/4000,delta=.03)

    def test_terminal_price_preserves_actions_and_respects_deep_cost(self):
        def response(cost,pot,callers=0,terminal=True):
            return postprior70.prior(("Ks","4h","9c"), ("9d","Qc"), position="CO",
                due=cost,call=cost,minimum=None,active=3,callers=callers,raises=1,
                facing=(cost,pot-cost,2),total=pot,stack=cost,last=True,bb=6,terminal172=terminal)
        for payment,pot in ((30,330),(600,720)):
            mass, target = response(payment,pot)
            self.assertAlmostEqual(sum(mass),1.)
            self.assertIsNone(target)
            self.assertEqual(mass[2],0.)
            self.assertLessEqual(mass[0],response(payment,pot,terminal=False)[0][0])
        self.assertLess(response(30,330)[0][0], response(600,720)[0][0])
        self.assertLess(response(600,1320,1)[0][0], response(600,720)[0][0])

    def test_formal_generic_branch_and_dynamic_model_never_mix(self):
        with patch.object(jam172,"apply",side_effect=AssertionError("synthetic leak")):
            q = base73.run(table(4,"flop"),samples=24,seed=12,refine=False)
        self.assertFalse(q["baseline"]["jam172"]["conditioned_seats"])
        jam = next(r for r in q["actions"] if r["action"]=="ALL_IN")
        self.assertGreater(jam["trace"]["postflop_terminal_price172"],0)
        baseline = base73.run
        captured = []
        def hook(*args, **opts):
            result = baseline(*args,**opts)
            captured.append(result)
            return result
        slots = {i:f"p{i}" for i in range(1,8)}
        state = Round(list(slots.values()),[],[])
        with patch.object(base73,"run",hook):
            dynamic167.simulate(74171,slots,state,2,engine=True,samples=24)
        q = captured[0]
        self.assertEqual(q["baseline"]["jam172"]["conditioned_seats"],[5,6])
        self.assertEqual(q["ranges"][7]["jam172"]["reason"],"no_actions")
        for seat in (5,6):
            row = q["ranges"][seat]
            self.assertAlmostEqual(sum(row["updated_mass"].values()),1.)
            self.assertLessEqual(row["jam172"]["effective_combos"],row["legal_combos"])
            self.assertGreater(row["jam172"]["effective_combos"],1.)
        jam = next(r for r in q["actions"] if r["action"]=="ALL_IN")
        self.assertGreater(jam["trace"]["public_prefix172"],0)
        self.assertNotIn("postflop_terminal_price172",jam["trace"])
