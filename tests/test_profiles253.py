import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from poker_ai_pro import profiles132, profiles253 as p
from tests.test_profiles132 import database


class Profiles253(TestCase):
    def test_read_only_disjoint_sources_missing_and_no_identity(self):
        with TemporaryDirectory() as tmp:
            db = Path(tmp)/"private.sqlite"
            database(db)
            before = db.read_bytes()
            a = p.audit(db)
            self.assertEqual(db.read_bytes(),before)
            self.assertEqual(a["status"],"screened")
            s = a["summary"]
            self.assertEqual((s["train"]["hands"],s["holdout"]["hands"]),(20,7))
            self.assertLess(s["latest_train"],s["first_holdout"])
            self.assertEqual(a["metrics"]["vpip"]["train"]["n"],40)
            self.assertEqual(a["metrics"]["vpip"]["levels"],dict(player=7,position=7))
            self.assertEqual(a["metrics"]["cbet"]["observed"],{"no":20})
            self.assertNotIn("BB",a["positions"])  # hero
            self.assertNotIn("call_all_in",a["model"])
            self.assertFalse(a["fish"])
            self.assertEqual(a["metrics"]["vs_raise"]["observed"],dict(call=12,fold=8))
            for name in ("Zoom11","dealer","target","private.sqlite","personal_train","player_id"):
                self.assertNotIn(name,json.dumps(a))
            self.assertEqual(p.audit(db,squid=True)["status"],"insufficient")
            self.assertEqual(p.audit(db,bb=4)["status"],"insufficient")
            self.assertEqual(p.audit(db,cutoff="2025-12-02T00:00:00Z")["summary"]["total"]["hands"],1)
            self.assertEqual(p.audit(None)["status"],"not_provided")
            with self.assertRaises(ValueError):
                p.checked(a,True,6)
            p.checked(a,False,6)
            a["persons"][0]["vpip"]["probabilities"]["yes"] = 1.1
            with self.assertRaises(ValueError):
                p.checked(a,False,6)

    def test_late_or_equal_time_data_cannot_change_training_or_profile_bot(self):
        rows = [dict(source=i//3,hand=i,at=i,metric="vpip",player=1,position="BTN",
                     action="yes" if i%2 else "no",fish="held") for i in range(12)]
        rows += [dict(rows[0],at=6,hand=100),dict(rows[3],at=10,hand=101)]
        a = p._evaluate(rows)
        self.assertEqual(a["summary"]["dropped_late"],2)
        self.assertEqual(a["fish"]["held"]["vpip"]["hands"],6)
        for row in rows:
            if row["at"]>=6:
                row.update(player=99,action="no",fish="open",position="BB")
        b = p._evaluate(rows)
        for field in ("model","persons","positions","fish","response_model"):
            self.assertEqual(a[field],b[field])
        rows[6]["hand"] = 0
        with self.assertRaises(ValueError):
            p._evaluate(rows)

    def test_all_in_prehand_evidence_and_correct_denominator(self):
        h = dict(button_seat=None,mode="classic_squid",sb=3,bb=6,
                 raw_json=json.dumps(dict(squid_remaining_after=1,classic_squid=True)))
        roster = [dict(ordinal=i,player_id=i,seat=None,position=pos,observed_name=str(i),
                       stack_start=21 if i==1 else 600) for i,pos in enumerate(("BTN","SB","BB"),1)]
        events = [dict(roster_ordinal=i,kind=k,amount=x) for i,k,x in
                  [(2,"blind",3),(3,"blind",6),(1,"raise",18),(2,"fold",0),(3,"call",12)]]
        rows = p._actions(h,roster,events,[],False,None)
        self.assertTrue(all(r["fish"] is None for r in rows))
        self.assertEqual([r["action"] for r in rows if r["metric"]=="call_all_in"],["no","yes"])
        self.assertEqual([r["action"] for r in rows if r["metric"]=="all_in"],["yes","no","no"])
        roster[0]["stack_start"] = None
        h["raw_json"] = json.dumps(dict(reviewed_squid_before=dict(verified=True,by_ordinal={"1":True,"2":False})))
        rows = p._actions(h,roster,events,[],False,None)
        self.assertFalse(any(r["metric"]=="call_all_in" for r in rows))
        self.assertEqual({r["player"]:r["fish"] for r in rows},{1:"held",2:"open",3:None})

    def test_no_raise_walk_excludes_big_blind_and_no_private_profile(self):
        roster = [dict(ordinal=i,player_id=i,seat=None,position=pos,observed_name=str(i),
                       stack_start=None) for i,pos in enumerate(("BTN","SB","BB"),1)]
        events = [dict(roster_ordinal=i,kind=k,amount=x) for i,k,x in
                  [(2,"blind",3),(3,"blind",6),(1,"fold",0),(2,"fold",0)]]
        rows = p._actions(dict(button_seat=None,mode="standard",sb=3,bb=6,raw_json="{}"),
                          roster,events,[],False,None)
        self.assertEqual(len(rows),4)
        self.assertTrue(all(r["metric"] in ("vpip","pfr") and r["action"]=="no" for r in rows))
        self.assertIsNone(profiles132.attach253(profiles132.pool(None),p.audit(None)))
