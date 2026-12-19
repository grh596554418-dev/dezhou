"""Check real execution and the bounded desktop schedule independently of win rates."""
from dataclasses import replace
import json
from unittest import TestCase
from unittest.mock import patch

from poker_ai_pro import base73, dynamic167, engine121, sampling170
from poker_ai_pro.adaptive97 import Schedule
from poker_ai_pro.risk100 import Preview
from poker_ai_pro.round162 import Round
from poker_ai_pro.sampling76 import Grouped
from poker_ai_pro.table111 import deal
from tests.test_engine121 import views


class Synthetic170(TestCase):
    def test_close_candidates_matchable_money_and_passive_calls(self):
        v = views(deal(1))[0]
        lead = dict(action="FOLD",target=0,total_ev=0)
        jam = dict(action="ALL_IN",target=v.ceiling,total_ev=-.5*v.bb)
        rows = [lead,jam]
        self.assertEqual(sampling170.screen(v,rows,lead)[0],"jam_close")
        jam["total_ev"] -= .1
        self.assertEqual(sampling170.screen(v,rows,lead)[0],"ordinary")
        self.assertEqual(sampling170.screen(v,rows,jam)[0],"jam_lead")
        self.assertEqual(sampling170.screen(v,[lead],lead)[0],"no_jam")
        self.assertEqual(sampling170.screen(replace(v,high=v.ceiling),rows,jam)[0],"passive")
        unmatched = replace(v,stacks=tuple(0 for _ in v.stacks))
        self.assertEqual(sampling170.screen(unmatched,rows,jam)[0],"passive")

    def test_same_view_same_seed_two_verified_solves(self):
        v = views(deal(4))[0]
        log = []
        with patch.object(base73,"run",wraps=base73.run) as run:
            action = engine121.policy(log=log,samples=24)(v)
        self.assertEqual([c.kwargs["samples"] for c in run.call_args_list],[24,400])
        a,b = run.call_args_list
        self.assertEqual(a.args,b.args)
        self.assertEqual(a.kwargs["seed"],b.kwargs["seed"])
        self.assertTrue(b.kwargs["sampling_risk"])
        audit = log[0]["sampling170"]
        self.assertEqual((audit["reason"],audit["draws"]),("jam_lead",424))
        self.assertEqual(audit["before"],list(engine121.policy(samples=24,resample=False)(v)))
        self.assertEqual(action,engine121.policy(samples=400)(v))
        self.assertEqual(audit["after"],list(action))
        self.assertEqual(log[0]["verification"],"verified")
        self.assertEqual(log[0]["groups"],20)
        json.dumps(log,allow_nan=False)

    def test_no_fallback_on_bad_input_binding_or_failed_review(self):
        v = views(deal(4))[0]
        original = base73.run
        for bad in (24,400):
            def corrupt(*args,**kwargs):
                q = original(*args,**kwargs)
                if kwargs["samples"]==bad:
                    q["baseline"]["input_sha256"] = "0"*64
                return q
            log = []
            with patch.object(base73,"run",side_effect=corrupt) as calls, self.assertRaises(engine121.EngineError):
                engine121.policy(log=log,samples=24)(v)
            self.assertEqual(calls.call_count,1 if bad==24 else 2)
            self.assertEqual(log[0]["status"],"blocked")
            self.assertNotIn("action",log[0])

    def test_ordinary_smoke_and_legacy_have_no_second_solve(self):
        for seed,n,mode,reason in ((1,24,True,"ordinary"),(4,12,True,"smoke_only"),
                                   (4,24,False,"fixed_replay"),(4,400,True,"fixed_budget")):
            log = []
            with patch.object(base73,"run",wraps=base73.run) as run:
                engine121.policy(log=log,samples=n,resample=mode)(views(deal(seed))[0])
            self.assertEqual(run.call_count,1)
            self.assertEqual(log[0]["sampling170"]["reason"],reason)
            self.assertEqual(log[0]["samples"],n)

    def test_dynamic_log_is_bound_to_played_move(self):
        seats = {i:f"p{i}" for i in range(1,7)}
        state = Round([*seats.values(),"away"],["away"],["away"])
        # Conditioning on the public prefix in V172 changes seed 1 to a fold.
        # Exercise both a normal decision and a real two-look decision.
        observed = set()
        for seed in (1,2):
            _,row = dynamic167.simulate(seed,seats,state,1,engine=True,samples=24)
            self.assertTrue(row["engine"])
            for note in row["engine"]:
                audit = note["sampling170"]
                observed.add(audit["triggered"])
                event = row["actions"][note["index"]]
                self.assertEqual(audit["after"],[event["kind"],event["target"]])
                self.assertEqual(note["samples"],400 if audit["triggered"] else 24)
                self.assertEqual(note["verified"],"verified")
        self.assertEqual(observed,{False,True})


class Desktop170(TestCase):
    def trial(self, robust, jam_ev, noise=.1):
        plans = [("FOLD",0),("CALL",12),("ALL_IN",300)]
        prices = [dict(effective_increase=x,pot=90,bb=6) for x in (0,0,288)]
        probe = Preview(plans,prices,None,plans[0],{},dict(input_snapshot={"state":{}}),None,21)
        schedule = Schedule(plans,risk=probe)
        paired = Grouped(plans)
        totals = {p:[0.,0.,0.] for p in plans}
        # Isolate scheduling from the solver. The old risk100 tests exercise
        # the real matrix, paired pressure, prefix replay and final verifier.
        with patch.object(probe,"_leaders",return_value=(plans[1],plans[robust],"B")):
            while schedule.next:
                while paired.draws < schedule.next:
                    swing = noise*(-1)**paired.n
                    values = [0.,10.+swing,jam_ev-swing/10]
                    paired.add(values)
                    for p,x in zip(plans,values):
                        totals[p][0] += x
                        totals[p][2] += x*x
                report = schedule.inspect(paired,totals)["adaptive97"]
        return report

    def test_neutral_separation_does_not_hide_robust_jam(self):
        for robust,jam,n in ((2,0,1200),(1,8,1200),(1,0,400)):
            d = self.trial(robust,jam)
            self.assertEqual(d["samples"],n)
            self.assertEqual(d["risk100"]["early170"]["triggered"],n==1200)
            self.assertEqual(d["trace"][0]["unresolved"],0)
            self.assertEqual(d["cap"],2400)
            self.assertEqual(d["trace"][0]["next_samples"],1200 if n==1200 else None)

    def test_near_jam_at_regular_budget_has_one_finite_reserve(self):
        d = self.trial(1,8,noise=80.)
        self.assertEqual(d["samples"],2400)
        self.assertEqual(d["risk100"]["sources"],["jam_close"])
        self.assertEqual(d["risk100"]["review170"]["reason"],"jam_close")
        self.assertIsNone(d["trace"][-1]["next_samples"])
