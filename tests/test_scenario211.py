"""Synthetic negative cases plus real tree output from the offline fixture."""
from contextlib import closing
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from poker_ai_pro import base73
from poker_ai_pro.dynamic_ev165 import attach
from poker_ai_pro.g54.p1_engine import _fingerprint, bind_input, LegalActionEngine
from poker_ai_pro.g54.p1_rules import derive_limits
from poker_ai_pro.g54.state import TableState
from poker_ai_pro.offline_review import scenario211 as sc
from poker_ai_pro.offline_review.training_capture import TrainingAdvice
from tests.test_advice184 import fixture


def blocked():
    row = fixture()
    snap = row["input_snapshot"]
    r, s = snap["replay"], snap["state"]
    s["squid_owners"][0] = None
    r["observed_squid"]["ownership"][0] = None
    raw = dict(reason="pink_counter_digit", value=4, confidence=.92)
    r.update(source_basis="capture_frame_sha256",
             squid_counter_evidence=dict(raw=raw, accepted=4, frame=r["frame"],
                        hero_badge=dict(value=None, reason="bottom_badge_covered_by_controls")),
             squid_evidence86=dict(owners=s["squid_owners"], frame=s["evidence"],
                        reason="nine_dealt_unconfirmed", recoveries=[], counter=raw,
                        remaining=4, hand=s["hand_id"]))
    attach(SimpleNamespace(**s), r, dict(status="blocked", detail="换轮或新玩家，需直读本方鱼标",
           hand_id=s["hand_id"], revision=s["revision"], frame_id=s["evidence"], capture_ns=500))
    bound = bind_input(TableState(**{k: tuple(v) if isinstance(v,list) else v for k,v in s.items()}), r)
    row.update(legal_actions=LegalActionEngine().generate(bound,derive_limits(bound)),
               input_snapshot_hash=_fingerprint(snap))
    return row


class Comparison(TestCase):
    def test_away_count_is_not_bounded_by_empty_seats(self):
        plans = sc.request(blocked())[1]
        self.assertEqual(plans, (((3,6,7,8),0,9), ((1,3,6,7,8),1,10)))
        self.assertFalse(sc._plans(set(range(1,10)), ["present"]*8+["absent"], 2))
        self.assertFalse(sc._plans(set(range(1,10)), ["present"]*8+["absent"], 1))
        self.assertFalse(sc._plans(set(range(1,10)), ["absent"]*9, 2))

    def test_bad_evidence_never_requested(self):
        for key in ("frame","conflict","recovery","payment","count","fingerprint","source"):
            row = blocked()
            r = row["input_snapshot"]["replay"]
            if key == "frame":
                r["dynamic164"]["frame_id"] = "previous"
            if key == "conflict":
                r["dynamic164"]["detail"] = "多名无鱼玩家离座，暂停结算"
            if key == "recovery":
                r["squid_evidence86"]["recoveries"] = [{"seat": 3}]
            if key == "payment":
                r["squid_payment_rule"]["amount_per_recipient"] = 5
            if key == "count":
                r["squid_counter_evidence"]["accepted"] = 3
            if key == "source":
                r["data_class"] = "DEMO"
            row["input_snapshot_hash"] = _fingerprint(row["input_snapshot"]) if key != "fingerprint" else ""
            self.assertIsNone(sc.request(row), key)

    def test_refuse_changed_menu_before_tree(self):
        for field in ("additional_cost","target_amount","max_amount","legality_status","step"):
            row = blocked()
            call = next(a for a in row["legal_actions"] if a["action_type"]=="CALL")
            call[field] = True
            with patch.object(base73,"run") as tree, self.assertRaises(ValueError):
                sc.observe(row,tree,{},0.)
            tree.assert_not_called()

    def test_preserve_real_ledger_and_exclude_hints_from_actions(self):
        row = blocked()
        original = deepcopy(row)
        now = [0.]
        with closing(TrainingAdvice(clock=lambda:now[0])) as ad, TemporaryDirectory() as tmp:
            ad.update(row)
            data = ad.job.result(timeout=10)
            ad.update(row)
            self.assertEqual(row, original)
            d = ad.decision
            self.assertEqual((d["source"],d["kind"],d["status"],d["actions"]),
                             ("simulation","conditional","hint",[]))
            rep = d["scenario211"]
            self.assertEqual(rep["call_cost"],6)
            self.assertFalse(rep["complete"] or rep["verified"] or rep["significant"])
            self.assertIn("离座",ad.profile_text)
            unheld,held = rep["cases"]
            self.assertEqual(data["baseline"]["level"],"blocked")
            self.assertEqual(len(unheld["rows"]),len(data["actions"]))
            for a,b,engine in zip(unheld["rows"],held["rows"],data["actions"]):
                self.assertEqual((a["action"],a["target"]),(b["action"],b["target"]))
                self.assertAlmostEqual(b["ev"],engine["chip_ev"])
                self.assertAlmostEqual(b["mc95"],engine["chip_mc95"])
                self.assertAlmostEqual(a["ev"]-9*a["per_away_holder"],engine["chip_ev"])
            path = Path(tmp)/"training_advice.jsonl"
            ad.log_rendered(path,1)
            self.assertEqual(json.loads(path.read_bytes())["actions"],[])
            self.assertIsNone(json.loads(path.with_name("profile148.jsonl").read_bytes())["usage"])
            data["conditional211"]["cases"][0]["target"] = 999999
            ad.update(row)
            self.assertEqual(ad.decision["status"],"missing_total")
            now[0] = 9.
            ad.update(row)
            self.assertEqual(ad.decision["status"],"expired")
            self.assertIsNone(ad.rendered)

    def test_callback_accounting(self):
        p = sc.Paths(float("inf"))
        with self.assertRaises(ValueError):
            p(("FOLD",0),0,())
        with self.assertRaises(TimeoutError):
            sc.Paths(0)(("FOLD",0),0,(2,))
        with self.assertRaises(ValueError):
            base73.run(fixture(),samples=10,refine=False,observe211=p)
        self.assertFalse(p.draws)

    def test_robust_requires_all_columns_and_original_status(self):
        row = blocked()
        menu = row["legal_actions"]
        actions = [dict(action="FOLD",target=0),dict(action="RAISE",target=24),dict(action="RAISE",target=36)]
        risk = dict(full_deduction=[0.,1.,1.],lead=1,overlap=False,changed=False,full_changed=False)
        base = dict(columns=[[1.,1.],[1.,.5]],payoff=[[0.,0.],[10.,11.],[5.,5.]],
                    sampling_risk=risk,input_sha256=sc.digest(row["input_snapshot"]),
                    level="B",method="restricted_maximin")
        data = dict(baseline=base,actions=actions,samples=400)
        decision = dict(level="B",status="ready",source="estimate",actions=[actions[1]],
                        criterion_changed=False,sampling_overlap=False,scenario_sensitive=False,
                        verify81=dict(status="verified"), confidence=dict(label="较稳定"))
        def review():
            report = sc.reviewed(data,row,decision["verify81"])
            payload = dict(data, review211=report,digest211=sc.digest([report,actions]))
            return sc.show(payload,decision,row["input_snapshot"],row)
        self.assertEqual(review()["kind"],"robust")
        base["payoff"][2][1] = 10.
        self.assertNotIn("kind",review())
        base["payoff"][2][1] = 12.
        self.assertFalse(review()["scenario211"]["unanimous"])
        base["payoff"][2][1] = 5.
        decision["status"] = "verification_failed"
        self.assertNotIn("kind",review())
        decision.update(status="ready",source="formal")
        self.assertNotIn("kind",review())
        self.assertTrue(menu)
