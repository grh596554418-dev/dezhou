from dataclasses import replace
from math import sqrt
from statistics import mean, stdev
from unittest import TestCase

from poker_ai_pro import deep255 as deep, dynamic167, hand112, round162, scenarios254


class Deep255(TestCase):
    def test_menu_world_pairing_and_independent_statistics(self):
        row = scenarios254.generate(255,27)
        v = scenarios254.view(row)
        self.assertFalse(v.due)
        move = ("CHECK",v.call)
        a = deep.solve(v,row["holders"],move,seed=76,samples=8)
        self.assertIn("all_in",{k for r in a["actions"] for k in r["labels"]})
        self.assertEqual({f"{x}%" for x in deep.PERCENT},
                         {k for r in a["actions"] for k in r["labels"] if k.endswith("%")})
        self.assertEqual(a["actions"][0]["action"],"CHECK")
        self.assertFalse(any(r["action"]=="FOLD" for r in a["actions"]))
        self.assertIsNone(a["actions"][0]["conditional"])
        self.assertIsNone(a["leader"])
        self.assertFalse(a["stable"])
        b = deep.solve(v,row["holders"],move,seed=76,samples=4)
        self.assertEqual(b["draws"],a["draws"][:8])
        self.assertEqual(b["actions"],a["initial"]["actions"])
        self.assertEqual(b["pairs"],a["initial"]["pairs"])
        self.assertEqual([d["id"] for d in a["draws"]],list(range(1,17)))
        self.assertEqual(len({d["sha256"] for d in a["draws"]}),16)
        for i,r in enumerate(a["actions"]):
            hand112._decision(v,(r["action"],r["target"]))
            values = [sum(x["outcomes"][i][:2]) for x in a["draws"]]
            self.assertAlmostEqual(mean(values),r["total_ev"])
            self.assertAlmostEqual(r["total_ev"],r["chip_ev"]+r["squid_ev"])
            self.assertAlmostEqual(stdev(values),r["sd"])
            self.assertEqual(r["effective_samples"],16)
            self.assertAlmostEqual(sum(r[k] for k in deep.RESPONSES),1)
            if r["action"]!="CHECK":
                self.assertAlmostEqual(sum(r["conditional"].values()),1)
                self.assertEqual(r["response_count"],16)
        for p in a["pairs"]:
            diffs = [sum(x["outcomes"][p["i"]][:2])-sum(x["outcomes"][p["j"]][:2])
                     for x in a["draws"]]
            self.assertAlmostEqual(p["delta"],mean(diffs))
            self.assertAlmostEqual(p["se"],stdev(diffs)/sqrt(16))
            self.assertAlmostEqual(p["low"],mean(diffs)-a["critical"]*p["se"])
            self.assertAlmostEqual(p["high"],mean(diffs)+a["critical"]*p["se"])
            self.assertFalse(p["separated"])

    def test_all_in_call_alias_and_public_prefix_binding(self):
        row = scenarios254.generate(255,13,squid=False)
        v = scenarios254.view(row)
        a = deep.solve(v,None,("FOLD",0),seed=255,samples=2)
        self.assertEqual([x["action"] for x in a["actions"]],["FOLD","CALL"])
        self.assertIn("all_in",a["actions"][1]["labels"])
        self.assertEqual(a["actions"][0]["chip_ev"],0)
        self.assertTrue(all(x["squid_ev"]==0 for x in a["actions"]))
        with self.assertRaises(ValueError):
            deep.solve(replace(v,last=not v.last),None,("FOLD",0),seed=255,samples=2)
        with self.assertRaises(TimeoutError):
            deep.solve(v,None,("FOLD",0),seed=255,samples=2,should_stop=lambda:True)

    def test_dynamic_short_table(self):
        slots = {s:str(s) for s in range(1,8)}
        deal = dynamic167._deal(18,slots,4,4)
        views = []
        def policy(v):
            views.append(v)
            return ("CALL" if v.due else "CHECK"),v.call
        hand112._play(deal,policy,tuple(slots),None)
        v = views[0]
        state = round162.Round([*slots.values(),"away"],["away",str(v.seat)],["away"],4)
        q = deep.solve(v,None,("CALL",v.call),seed=12,samples=2,dynamic=(state,slots))
        self.assertTrue(all(x["squid_ev"]==0 for x in q["actions"]))
        blocked = round162.Round([*slots.values(),"a","b"],[],["a","b"],4)
        with self.assertRaises(ValueError):
            deep.solve(v,None,("CALL",v.call),seed=12,samples=2,dynamic=(blocked,slots))

    def test_paired_separation_requires_nonzero_variation_and_no_overlap(self):
        choices = {("CHECK",0):[],("BET",6):[]}
        def result(values):
            return deep._stats(choices,[dict(outcomes=[[x,0,"no_response"],[0,0,"no_response"]])
                                        for x in values])
        self.assertIsNone(result([.1]*33)["leader"])
        self.assertIsNone(result([-1,1]*30)["leader"])
        self.assertIsNone(result([10,11]*14)["leader"])
        self.assertEqual(result([10,11]*30)["leader"],0)
        self.assertEqual(result([-10,-11]*30)["leader"],1)
