from dataclasses import replace
import json
from math import sqrt
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from poker_ai_pro.hand112 import play

from poker_ai_pro import batch115, leaks117
from poker_ai_pro.bots113 import play_hand
from poker_ai_pro.table111 import deal


class LeakReview(TestCase):
    def test_cluster_error_and_excluding_one_loss_seed(self):
        # Two seed totals -4 and +2 with two and one decisions respectively.
        row=leaks117._group("action","CALL",[2,3,-2.,20.,-6.,5.,-4.])
        self.assertAlmostEqual(row["mean_bb"],-2/3)
        self.assertAlmostEqual(row["se_bb"],sqrt(2*((-4+4/3)**2+(2+2/3)**2))/3)
        self.assertFalse(row["negative_without_worst_seed"])
        self.assertTrue(leaks117._group("style","nit",[2,2,-4.,10.,-4.,2.,-3.])["negative_without_worst_seed"])

    def test_replay_reroutes_one_decision_and_verifies_engine(self):
        with TemporaryDirectory() as root:
            batch=batch115.run(3,9,workers=1,root=root)
            result=leaks117.analyze(batch,top=2,crosscheck=1)
            self.assertEqual(result["hands"],9)
            self.assertTrue(result["bad_examples"])
            self.assertEqual(result["checks"][0]["verification"],"verified")
            self.assertEqual(result["checks"][0]["status"],"matched")
            self.assertEqual(result["checks"][0]["groups"],20)
            self.assertEqual(result["bad_examples"],leaks117.analyze(batch,top=2,crosscheck=0)["bad_examples"])
            json.dumps(result,allow_nan=False)
            for axis in ("position","street","hand_class","pressure","style","action","contrast"):
                self.assertEqual(sum(g["n"] for g in result["groups"] if g["axis"]==axis),result["decisions"])
            example=result["bad_examples"][0]
            self.assertLess(example["delta_bb"],0)
            d,r,_=next(item for item in batch115.replay(batch) if item[0].seed==example["seed"])
            event=r.events[example["index"]]
            self.assertEqual((event.seat,event.kind),(example["seat"],example["kind"]))
            # A fold after the selected call loses no further chips.
            self.assertEqual(event.kind,"CALL")
            sunk=d.forced[event.seat-1]+sum(e.paid for e in r.events[:example["index"]] if e.seat==event.seat)
            self.assertAlmostEqual(example["delta_bb"],(r.net[event.seat]+sunk)/d.bb)

    def test_truncated_squid_round_is_one_unit(self):
        with TemporaryDirectory() as root:
            batch=batch115.run(4,1,workers=1,root=root,squid=True,max_hands=5,bb=4)
            result=leaks117.analyze(batch,seat=5,crosscheck=0)
            self.assertEqual((result["hands"],result["incomplete"]),(5,1))
            self.assertTrue(result["groups"])
            self.assertTrue(all(g["units"]==1 and g["se_bb"] is None for g in result["groups"]))
            self.assertEqual(leaks117._continuation(set(range(1,9)),9),-48)
            self.assertEqual(leaks117._continuation(set(range(1,9)),1),6)

    def test_engine_record_excludes_hidden_cards_and_results(self):
        d=deal(73)
        r=play_hand(73)
        first=leaks117.snapshot(d,r,0)
        hidden=list(d.holes)
        hidden[0],hidden[1]=hidden[1],hidden[0]
        altered=replace(d,holes=tuple(hidden),board=d.board[::-1])
        self.assertEqual(first,leaks117.snapshot(altered,replace(r,net={},payouts={}),0))
        state=first["input_snapshot"]["state"]
        self.assertEqual((state["visible_cards"],state["hero_cards"]),([],list(d.holes[6])))

    def test_invalid_review_controls(self):
        for kwargs in (dict(seat=True),dict(top=0),dict(crosscheck=-1)):
            with self.assertRaises(ValueError):
                leaks117.analyze({},**kwargs)


    def test_real_river_jam_and_call_canonicalization(self):
        d=deal(73)
        def policy(v):
            if v.street=="river":
                return "ALL_IN",v.ceiling
            if v.seat not in (8,9):
                return "FOLD",0
            return ("CALL" if v.due else "CHECK"),v.call
        r=play(d,policy)
        i=len(r.events)-1
        self.assertEqual(leaks117._alternative(r.events[i-1]),("CHECK",0))
        self.assertEqual(leaks117._alternative(r.events[i]),("FOLD",0))
        check=leaks117._check(d,r,i,None)
        self.assertEqual(check["status"],"enumerated")
        self.assertEqual((check["samples"],check["enumerated_combos"]),(0,990))
        self.assertIsNone(check["interval_bb"])
        self.assertAlmostEqual(check["delta_bb"],check["candidates"][1][2])
        self.assertTrue(check["supports_loss"])

    def test_missing_contrast_never_certifies_loss(self):
        from poker_ai_pro.base73 import run
        d=deal(4,button=9)
        r=play_hand(4,button=9)
        q=run(leaks117.snapshot(d,r,1),seed=117,samples=400,refine=False,sampling_risk=True)
        # Remove a non-reference pair. The underlying policy can still be
        # verified, but its simultaneous comparison family is incomplete.
        ref=q["baseline"]["sampling_risk"]["reference_index"]
        pairs=q["paired71"]["pairs"]
        pairs.remove(next(p for p in pairs if ref not in (p["i"],p["j"])))
        with patch("poker_ai_pro.base73.run",return_value=q):
            report=leaks117._check(d,r,1,None)
        self.assertIn(report["status"],("unverified","pair_unavailable"))
        self.assertFalse(report.get("supports_loss"))
        self.assertNotIn("delta_bb",report)
