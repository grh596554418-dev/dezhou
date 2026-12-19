"""Training path all the way from missing badges and counter to verified estimates."""
from contextlib import closing
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from poker_ai_pro import base73, dynamic_ev165
from poker_ai_pro.live_g54 import LiveG54
from poker_ai_pro.observation import Field
from poker_ai_pro.state import TableState
from poker_ai_pro.seat_rules import positions_by_seat
from poker_ai_pro.offline_review.dynamic164 import Dynamic164
from poker_ai_pro.offline_review.training_capture import TrainingAdvice, display, estimate
from tests import test_dynamic164
from tests.test_advice184 import model


class Ledger218(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)/"audit.jsonl"
        self.engine = LiveG54(self.path.with_suffix(".sqlite"),"3/6","classic-squid")
        self.f = test_dynamic164.DynamicEvidence()
        self.f.setUp()
        self.f.d = Dynamic164(6,panel_names=True)
        self.frame()
        self.frame()

    def frame(self, hidden=(), missing=False, conflict=False, hand=1, counter=7):
        f=self.f
        with patch.object(f.d,"observe"):
            f.frame(hand,9,(3,),left=counter,unknown=hidden)
        fields=f.o.fields
        fields["dealer"]=Field(4,1)
        bets=(0,6,3,0,0,0,0,0,0)
        for i,bet in enumerate(bets,1):
            fields[f"seat.{i}.bet"]=Field(bet,1)
        if missing:
            fields["squid.remaining"]=Field()
        if conflict:
            fields["squid.seat.3"]=Field("absent",.96,reason="clear_badge_area")
        self.state=TableState(f.index,"ok",hand_id=f.st.hand_id,street="preflop",dealer=4,
            evidence=f.o.frame_id,hero_cards=("Ac","Jh"),visible_cards=(),pot=36,hand_start_kind="opening",
            seats=(True,)*9,contributions=bets,stacks=tuple(997-b for b in bets),hero_to_act=True,
            squid_owners=tuple(fields[f"squid.seat.{s}"].value for s in range(1,10)),
            squid_remaining=fields["squid.remaining"].value)
        f.d.observe(self.state,f.o,f.ids)

    def decision(self, **kwargs):
        self.frame(**kwargs)
        s=self.state
        before=deepcopy(self.f.o)
        tracker=SimpleNamespace(collected={"preflop":27},dynamic164=self.f.d,
                                balanced={"preflop":(s.contributions,())})
        result=self.engine.evaluate(s,tracker=tracker,route=(),positions=positions_by_seat(4,set(range(1,10))),
            identities=(),source="a"*64,frame=self.f.index,log_path=self.path,scope="test",observation=self.f.o)
        self.assertEqual(self.f.o,before)
        self.assertEqual(result["ledger_status"],"READY",result.get("failure_reason"))
        return result

    def test_same_hand_lock_preserves_estimate_and_task(self):
        reference=None
        with closing(TrainingAdvice(evaluate_tree=lambda *a,**kw:model())) as ad:
            for options in ({},dict(hidden=(1,3)),dict(missing=True),dict(hidden=range(1,10),missing=True),{}):
                result=self.decision(**options)
                snap=result["input_snapshot"]
                replay=snap["replay"]
                if options:
                    self.assertIn("locks218",replay["dynamic164"])
                if options.get("missing"):
                    self.assertIsNone(snap["state"]["squid_remaining"])
                    self.assertIsNone(replay["squid_counter_evidence"]["raw"]["value"])
                for seat in options.get("hidden",()):
                    self.assertIsNone(snap["state"]["squid_owners"][seat-1])
                    self.assertIsNone(replay["squid_counter_evidence"]["badges218"][str(seat)]["value"])
                game=base73.run(result,seed=218,samples=20,refine=False)
                decision=estimate(game,display,require_verified=True,snapshot=snap)
                self.assertEqual(decision["status"],"ready",decision)
                self.assertEqual(decision["verify81"]["status"],"verified")
                scores=[(a["action"],a["target"],a["chip_ev"],a["total_ev"]) for a in game["actions"]]
                ad.update(result)
                current=(scores,result["legal_actions"],ad.job)
                self.assertIsNotNone(ad.job)
                if reference is None:
                    reference=current
                self.assertEqual(reference,current)

    def test_conflicting_direct_badge_cannot_be_recovered(self):
        result=self.decision(conflict=True,missing=True)
        snap=result["input_snapshot"]
        current,_=dynamic_ev165.resolve(SimpleNamespace(**snap["state"]),snap["replay"],list(range(1,10)),6)
        self.assertIsNone(current)
        game=base73.run(result,seed=218,samples=12,refine=False)
        self.assertNotEqual(estimate(game,display,require_verified=True,snapshot=snap)["status"],"ready")

    def test_cross_hand_only_positive_lock(self):
        self.frame(hand=2,hidden=(3,))
        result=self.decision(hand=2,hidden=(3,))
        snap=result["input_snapshot"]
        self.assertEqual(snap["replay"]["dynamic164"]["locks218"]["owners"],{"3":"present"})
        game=base73.run(result,seed=218,samples=12,refine=False)
        self.assertEqual(estimate(game,display,require_verified=True,snapshot=snap)["status"],"ready")

    def test_counter_conflict_is_not_a_missing_read(self):
        result=self.decision(hidden=(3,),counter=8)
        game=base73.run(result,seed=218,samples=12,refine=False)
        self.assertNotEqual(estimate(game,display,require_verified=True,snapshot=result["input_snapshot"])["status"],"ready")

    def test_rebound_tampering_is_rejected(self):
        snap=self.decision(hidden=(3,),missing=True)["input_snapshot"]
        for name in ("source_ns","remaining","owners","cross_hand"):
            replay=deepcopy(snap["replay"])
            packet=replay["dynamic164"]
            packet["locks218"][name]=dict(source_ns=packet["capture_ns"],remaining=8,
                                         owners={"3":"absent"},cross_hand=True)[name]
            state=SimpleNamespace(**snap["state"])
            dynamic_ev165.attach(state,replay,packet)
            self.assertIsNone(dynamic_ev165.resolve(state,replay,list(range(1,10)),6)[0])
