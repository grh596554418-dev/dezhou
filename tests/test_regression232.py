"""Candidate acceptance. Exercise cross-version behavior without live capture."""
import json
import os
from argparse import Namespace
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from unittest import TestCase, skipUnless
from unittest.mock import patch

from poker_ai_pro.decision223 import RULES, diagnose
from poker_ai_pro.effective230 import effective
from poker_ai_pro.live_g54 import LivePrefix
from poker_ai_pro.offline_review import conservative231, grade212, panel
from poker_ai_pro.offline_review.dynamic164 import Dynamic164
from poker_ai_pro.offline_review.training_capture import TrainingAdvice
from tests import test_conservative231, test_dynamic164, test_restore229
from tests import test_wager227, test_closing228


class Combined232(TestCase):
    def test_conservative_revalidation(self):
        f=test_conservative231.Conservative231()
        f.setUp()
        f.r["conservative231"]=f.proof()
        now=[1]
        adv=TrainingAdvice(clock=lambda:now[0])
        self.addCleanup(adv.close)
        adv.update(f.r)
        self.assertTrue(adv.compatible221(f.r))
        state=f.r["input_snapshot"]["state"]
        for key,new in (("hero_to_act",False),("hero_cards",("As","Ad")),("evidence","changed")):
            old=state[key]
            state[key]=new
            self.assertFalse(adv.compatible221(f.r))
            state[key]=old
        now[0]=7
        adv.update(f.r)
        now[0]=9
        self.assertFalse(adv.compatible221(f.r))
        adv.update(f.r)
        self.assertEqual(adv.decision["status"],"expired")

    def test_rebuilt_holder_survives_cover_and_replacement(self):
        f = test_dynamic164.DynamicEvidence()
        f.setUp()
        f.d = Dynamic164(6,panel_names=True)
        self.assertEqual(f.pair(1,6),"verified")
        f.frame(2,8,gap=True)
        self.assertEqual(f.pair(3,9,(2,9)),"verified")
        owner = f.d.ledger.seats[9]
        self.assertEqual(f.frame(3,9,(2,9),cover=True)["status"],"verified")
        f.names[8] = 34
        f.ids.occupant_generation[9] += 1
        self.assertEqual(f.pair(4,9,(2,),7),"verified")
        current=f.d.ledger.current
        self.assertIn(owner,current.holders & current.away)
        self.assertNotIn(f.d.ledger.seats[9],current.holders)

    def test_history_proof_and_conflicting_amounts(self):
        p = LivePrefix()
        feed=test_restore229.Recovery229().feed
        feed(p,0,81,0)
        feed(p,1,None,24,True)
        feed(p,2,105,24)
        self.assertEqual(p.rows[1]["contributions"][0],30)
        self.assertEqual(p.rows[1]["pot"],105)
        wager=test_wager227.Wager227()
        self.assertEqual(wager.compare()[0]["kind"],"call")
        self.assertFalse(wager.compare(pot=143))
        closing=test_closing228.Closing228()
        closing.setUp()
        self.assertEqual(closing.check(),(6,)*9)
        self.assertIsNone(closing.check(82))

    def test_dead_money_and_folded_seats_have_no_profile_or_cap(self):
        f = test_conservative231.Conservative231()
        f.setUp()
        self.assertEqual(len(RULES),38)
        self.assertEqual(RULES[12].after_fold,"ignore")
        s=replace(f.s,stacks=(1100,5000)+(None,)*7,folded217=tuple(range(3,10)))
        self.assertEqual(effective(s,set(range(1,10)),s.folded217),
                         {"2":dict(street_cap=1100,covers=True)})
        f.p.update(participants215=dict(contenders=[1,2]),
                   history_evidence={str(i):dict(status="NO_MATCHING_GAME") for i in range(2,10)})
        row=conservative231.annotate(dict(status="ready",source="estimate",text="模拟"),f.p)
        self.assertEqual(row["generic231"],["2"])
        self.assertTrue(conservative231.capture(f.r,s,f.o,set(range(1,10))))
        f.p["dynamic164"]=dict(status="blocked")
        self.assertFalse(conservative231.capture(f.r,s,f.o,set(range(1,10))))
        self.assertIn(24,[item["rule"] for item in diagnose(f.p,f.r)])

    @skipUnless(os.environ.get("POKER_TEST_TK")=="1","hidden Tk")
    def test_panel_logs_conservative_and_withdraws(self):
        import tkinter as tk
        root=tk.Tk()
        root.withdraw()
        args=Namespace(demo=True,ldplayer=True,ldplayer_training=True,blinds="3/6",game="classic-squid")
        with patch.object(panel,"source_frames",return_value=(x for x in ())):
            view=panel.Panel(root,args,None,None)
        self.addCleanup(view.close)
        fixture=test_conservative231.Conservative231()
        fixture.setUp()
        fixture.r["conservative231"]=fixture.proof()
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/"training_advice.jsonl"
            view.training_result=fixture.r
            view.review_input=(fixture.o,fixture.s,3,(900,1200))
            view.show_training_frame(3,path,perf_counter_ns()+1_000_000_000)
            log=json.loads(path.read_bytes())
            self.assertEqual(log["metric"],"conservative")
            self.assertEqual(log["latency80"]["grade212"]["kind"],"conservative")
            self.assertEqual(view.advice_grade212.cget("text"),grade212.LABELS["conservative"])
            self.assertIn("保守建议",view.training_text.cget("text"))
            self.assertEqual(log["decision"]["action"],"CHECK")
            view.clear_training()
            self.assertEqual(view.advice_grade212.cget("text"),grade212.LABELS["unknown"])
