from unittest import TestCase

from poker_ai_pro import (base73, deep255, drills254, engine121, leaks256 as leaks,
                          scenarios254)


def example(seed,delta,*,kind="blind_defense",chip=None,fish=0):
    # Deliberately injected paired profits, not a forecast about this hand.
    scene = scenarios254.generate(seed,0,scenario=kind)
    v = scenarios254.view(scene)
    owners = scene["holders"]
    raw = engine121.snapshot(v,owners)["input_snapshot"]
    choices = {("FOLD",0):[],("CALL",v.call):[]}
    draws = [dict(id=i+1,weight=1,outcomes=[[0,0,"no_response"],
              [(delta if chip is None else chip)+(-1)**i,fish,"no_response"]]) for i in range(80)]
    a = deep255._stats(choices,draws[:40])
    b = deep255._stats(choices,draws)
    evidence = dict(b,initial=a,initial_samples=40,move=["FOLD",0],draws=draws,
                    input_sha256=base73.digest(raw),stable=a["leader"] is not None and a["leader"]==b["leader"])
    return dict(view=v,holders=owners,move=("FOLD",0),review=evidence,unit=str(seed),ref=f"fixture/{seed}")


def by_code(report):
    return {x["code"]:x for x in report["issues"]}


class Leaks256(TestCase):
    def test_only_voluntary_multiway_contests(self):
        self.assertNotIn("multi",leaks._codes(example(30,0,kind="open")))
        self.assertIn("multi",leaks._codes(example(30,0,kind="multi_call")))

    def test_identifiable_defense_leak_and_clean_control(self):
        rs = [example(i,12) for i in range(3)]+[example(4,-12),example(5,0)]
        audit = leaks.analyze(rs+[rs[0],dict(example(6,12),review=None)])
        x = by_code(audit)["blind_fold"]
        self.assertEqual(x["grade"],"suspected")
        self.assertEqual((x["opportunities"],x["reviewed"],x["hits"],x["units"]),(6,5,3,3))
        self.assertAlmostEqual(x["rate"],.6)
        self.assertAlmostEqual(x["loss_bb"],2)
        self.assertGreater(x["score"],0)
        self.assertEqual(audit["duplicates"],1)
        self.assertIn("fixture/1",leaks.render(audit))
        clean = leaks.analyze([example(i,-20) for i in range(5)]+[example(5,0)])
        self.assertTrue(all(not x["hits"] and x["grade"]=="insufficient" for x in clean["issues"]))

    def test_no_promotion_from_single_hand_or_later_results(self):
        rs = [dict(example(i,42),unit="one",profit=-1000) for i in range(3)]
        a = leaks.analyze(rs)
        self.assertEqual(a,leaks.analyze([dict(r,profit=5000) for r in rs]))
        self.assertEqual(by_code(a)["fold"]["grade"],"insufficient")
        self.assertIn("fixture/0",leaks.render(a))
        r = rs[0]
        self.assertEqual(leaks.priority(r),0)
        self.assertGreater(leaks.priority(dict(r,review=None)),0)
        r["review"]["input_sha256"] = "other"
        bad = leaks.analyze([r])
        self.assertEqual((bad["missing"],bad["confirmed"],bad["reviewed"]),(1,0,0))

    def test_exact_contradictions_separate_from_incomplete_evidence(self):
        r = example(8,0)
        bad = dict(action="CALL",target=r["view"].call,chip_ev=1.,squid_ev=0.,total_ev=100.)
        a = leaks.analyze([dict(r,note=dict(options=[bad])),dict(r,move=("CHECK",0)),
                           dict(r,note=dict(options=[{}]))])
        self.assertEqual((a["confirmed"],a["missing"]),(2,1))
        self.assertEqual(a["issues"][0]["grade"],"confirmed")
        self.assertIn("EV",a["issues"][0]["reason"])
        # A held badge cannot earn a second payment.
        v = r["view"]
        impossible = dict(bad,chip_ev=0.,squid_ev=2.,total_ev=2.)
        self.assertEqual(leaks.analyze([dict(r,holders=[v.seat],note=dict(actions=[impossible]))])["confirmed"],1)

    def test_fish_tradeoff_and_normal_engine(self):
        rs = [example(i,6,chip=-6,fish=12) for i in range(3)]
        self.assertEqual(by_code(leaks.analyze(rs))["fish"]["grade"],"suspected")
        self.assertEqual(by_code(leaks.analyze([example(i,6) for i in range(3)]))["fish"]["hits"],0)
        scene = scenarios254.generate(256,7)
        note = drills254.decide(scene,samples=8)
        report = leaks.analyze([dict(view=scenarios254.view(scene),holders=scene["holders"],
                      move=(note["action"],note["target"]),note=note,unit="1",ref="case")])
        self.assertEqual((report["confirmed"],report["missing"],report["decisions"]),(0,0,1))
