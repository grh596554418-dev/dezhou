"""Independent training prefixes from table111. No external scenario corpus."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from poker_ai_pro import base73, engine121, hand112, sampling170, table111


def blind_prefix(seed):
    d = table111.deal(seed)
    seen = []
    def choose(v):
        if v.seat not in (d.sb_seat,d.bb_seat):
            return "FOLD",0
        if v.street=="preflop":
            if v.seat==d.sb_seat:
                return "RAISE",3*v.bb
            seen.append(v)
        return ("CALL" if v.due else "CHECK"),v.call
    hand112.play(d,choose,stacks={i:16*d.bb for i in table111.SEATS})
    return seen[0]


class Confirmation(TestCase):
    def test_opposite_direction_changes_get_one_confirmed_solve(self):
        # Both positive neutral actions are separated by less than the
        # paired uncertainty at 400. The last solve can go either way.
        for case,seed,first,second in ((61171197,785657,"ALL_IN","RAISE"),
                                       (61171255,785663,"RAISE","ALL_IN")):
            v = blind_prefix(case)
            entries = []
            with patch.object(base73,"run",wraps=base73.run) as run:
                chosen = engine121.policy(samples=24,seed=seed,log=entries)(v)
            self.assertEqual([c.kwargs["samples"] for c in run.call_args_list],[24,400,1200])
            self.assertTrue(all(c.kwargs["seed"]==seed and c.args==run.call_args.args
                                for c in run.call_args_list))
            audit = entries[0]["sampling170"]
            self.assertEqual((audit["draws"],audit["final"]),(1624,1200))
            follow = audit["confirm174"]
            self.assertTrue(follow["triggered"])
            self.assertEqual((audit["before"][0],follow["before"][0]),(first,second))
            self.assertTrue(follow["first"]["overlap"])
            self.assertTrue(follow["changed"])
            self.assertEqual(follow["after"],audit["after"])
            self.assertEqual(follow["overlap"],follow["last"]["overlap"])
            self.assertEqual(list(chosen),follow["after"])
            self.assertEqual(entries[0]["verification"],"verified")
            self.assertEqual(chosen,engine121.policy(samples=1200,seed=seed)(v))

    def test_invalid_last_solve_never_uses_earlier_decision(self):
        original = base73.run
        def corrupt(*a,**kw):
            q = original(*a,**kw)
            if kw["samples"]==1200:
                q["baseline"]["input_sha256"] = "0"*64
            return q
        log=[]
        with patch.object(base73,"run",side_effect=corrupt),self.assertRaises(engine121.EngineError):
            engine121.policy(samples=24,seed=785657,log=log)(blind_prefix(61171197))
        self.assertEqual(log[0]["status"],"blocked")
        self.assertNotIn("action",log[0])

    def test_limits_and_shallow_call_direction(self):
        j,c = ("ALL_IN",140),("CALL",12)
        v = SimpleNamespace(bb=4,due=8)
        def check(price=140,pot=62,call_ev=21.,low=-1.,high=3.):
            q = dict(actions=[dict(action="CALL",target=12,total_ev=call_ev),
                              dict(action="ALL_IN",target=140,total_ev=22.)],
                     paired71=dict(pairs=[dict(i=0,j=1,low=low,high=high)]),
                     baseline=dict(sampling_risk=dict(plan_indices=[0,1],
                         deep_prices=[{},dict(pot=pot,effective_increase=price)])))
            return sampling170._confirm(v,j,c,q)
        self.assertTrue(check()["triggered"])
        self.assertIsNone(check(price=160,pot=200))
        self.assertIsNone(check(price=141))
        self.assertIsNone(check(price=0))
        self.assertIsNone(check(call_ev=0))
        self.assertIsNone(check(low=1.))
        self.assertIsNone(sampling170._confirm(v,j,j,{}))
        self.assertIsNone(sampling170._confirm(v,c,("RAISE",24),{}))

    def test_old_review_replay_keeps_400_budget(self):
        review = sampling170.review
        entries = []
        def legacy(*args,**opts):
            return review(*args,**opts,confirm=False)
        with patch.object(engine121,"review",side_effect=legacy):
            engine121.policy(samples=24,seed=785657,log=entries)(blind_prefix(61171197))
        audit = entries[0]["sampling170"]
        self.assertNotIn("confirm174",audit)
        self.assertEqual((audit["draws"],audit["final"]),(424,400))
        self.assertEqual(audit["after"][0],"RAISE")
