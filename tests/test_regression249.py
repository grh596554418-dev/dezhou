"""Decision boundaries across roster, evidence, simulation and display."""
from contextlib import closing
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from poker_ai_pro.dynamic_ev165 import attach, resolve
from poker_ai_pro.live_g54 import LiveG54
from poker_ai_pro.observation import Field
from poker_ai_pro.offline_review import dynamic164, fields241
from poker_ai_pro.offline_review.training_capture import TrainingAdvice
from poker_ai_pro.reveal246 import completed
from poker_ai_pro.route242 import flop_boundary
from poker_ai_pro.state import TableState
from tests import test_dynamic164 as fixtures
from tests.test_advice184 import model
from tests.test_fields241 import panel
from tests.test_money243 import decision
from tests.test_live87 import POSITIONS
from tests.test_opening244 import opening
from tests.test_reveal246 import flop
from tests.test_route242 import reveal


class Regression249(TestCase):
    def test_original_result_survives_only_irrelevant_changes(self):
        for fault in ("none","active_stack","folded_payment","qualification","sealed_value","expired"):
            now=[0.]
            record,state,replay=panel()
            with self.subTest(fault=fault), closing(TrainingAdvice(
                    clock=lambda:now[0], evaluate_tree=lambda *a,**kw:model())) as ui:
                ui.update(record)
                original=ui.job
                original.result(timeout=5)
                ui.update(record)
                self.assertEqual(ui.decision["status"],"ready")
                ui.remember247(record,SimpleNamespace(frame_id=state["evidence"],capture_ns=100))
                ui.clear("occluded247")
                self.assertFalse(ui.decision["actions"])
                replay["resume247"]=dict(source_frame=state["evidence"],source_ns=100,
                                         frame="desktop:1669",capture_ns=2_500_000_100)
                replay["frame"]=1669
                state["evidence"]="desktop:1669"
                state["names"]=["corrected"]*9
                state["hero.call_cost"]=9999
                state["seats"][1]=False
                state["stacks"][1]=None
                self.assertIsNone(fields241.core_issue(state,replay))
                now[0]=2.5
                if fault=="active_stack":
                    state["stacks"][2]=None
                elif fault=="folded_payment":
                    state["contributions"][1]=None
                elif fault=="qualification":
                    state["squid_owners"][2]="absent"
                elif fault=="sealed_value":
                    original.result()["actions"][0]["chip_ev"]=100
                elif fault=="expired":
                    now[0]=3.
                ui.update(record)
                if fault=="none":
                    self.assertIs(ui.job,original)
                    self.assertEqual(ui.resumed247,1)
                    self.assertEqual(ui.jobs221.snapshot()["counts"]["started"],1)
                    now[0]=3.
                    ui.update(record)
                    self.assertEqual(ui.decision["status"],"expired")
                    self.assertFalse(ui.decision["actions"])
                else:
                    self.assertIsNot(ui.job,original)
                    self.assertEqual(ui.resumed247,0)
                    if fault in ("folded_payment","active_stack"):
                        self.assertIsNone(ui.job)
                        self.assertEqual(ui.decision["status"],"verification_failed")

    def test_late_worker_cannot_supply_overlay_cache(self):
        now=[0.]
        record,state,_=panel()
        with closing(TrainingAdvice(clock=lambda:now[0],evaluate_tree=lambda *a,**kw:model())) as ui:
            ui.update(record)
            ui.job.result(timeout=5)
            now[0]=8.
            ui.update(record)
            self.assertEqual(ui.decision["status"],"expired")
            ui.remember247(record,SimpleNamespace(frame_id=state["evidence"],capture_ns=100))
            ui.clear("occluded247")
            self.assertIsNone(ui._hidden247)
            self.assertFalse(ui.decision["actions"])

    def test_projection_never_hides_active_payment_or_unknown_action(self):
        state,tracker,route=decision()
        for error in ("none","active","unknown"):
            with self.subTest(error=error), TemporaryDirectory() as tmp:
                s=state
                events=route
                if error=="active":
                    s=replace(state,contributions=(15,0,*state.contributions[2:]))
                elif error=="unknown":
                    events=(*route,replace(route[-1],kind="unknown"))
                result=LiveG54(Path(tmp)/"none.db","3/6","standard").evaluate(
                    s,tracker=tracker,route=events,positions=POSITIONS,identities=(),
                    source="c"*64,frame=14,log_path=Path(tmp)/"events.jsonl")
                snapshot=result["input_snapshot"]
                replay=snapshot["replay"]
                issue=fields241.core_issue(snapshot["state"],replay)
                if error=="none":
                    self.assertIsNone(issue)
                    self.assertTrue(replay["history243"]["simulation_only"])
                    self.assertEqual(replay["history243"]["displayed"],state.pot)
                    self.assertIn("模拟",fields241.explanation(replay))
                else:
                    self.assertTrue(issue)
                    self.assertNotEqual(result["ledger_status"],"READY")
                    self.assertNotIn("history243",replay)

    def test_waiting_holder_has_settlement_but_no_wager_or_action(self):
        prefix,dealt=opening(3,6)
        f=fixtures.DynamicEvidence()
        f.setUp()
        f.d=dynamic164.Dynamic164(6,panel_names=True)
        self.assertEqual(f.pair(1,9,(2,4,5,6,7,8),2),"verified")
        owner=f.d.ledger.seats[6]
        row=prefix.rows[-1]
        for _ in range(2):
            with patch.object(f.d,"observe"):
                f.frame(2,tuple(sorted(dealt)),(2,4,5,7,8),2,extra=(6,))
            f.st.dealer=3
            f.o.fields.update({"dealer":Field(3,1),"seat.6.not_dealt":Field(True,1),
                               "squid.seat.6":Field("present",.9,reason="badge_match")})
            f.o.fields["pot.total"]=Field(row["pot"],1)
            for i,wager in enumerate(row["contributions"],1):
                f.o.fields[f"seat.{i}.bet"]=Field(wager,1)
            f.st.squid_owners=tuple(f.o.fields[f"squid.seat.{i}"].value for i in range(1,10))
            packet=f.d.observe(f.st,f.o,f.ids)
        self.assertEqual(packet["status"],"verified",packet)
        prefix.hand=f.st.hand_id
        state=TableState(f.st.revision,"ok",evidence=f.st.evidence,hand_id=prefix.hand,street="preflop",
                         dealer=3,hero_cards=("9c","2s"),hero_to_act=True,visible_cards=(),seats=(True,)*9,
                         stacks=row["stack_candidates"],pot=row["pot"],contributions=row["contributions"],
                         squid_remaining=2,squid_owners=f.st.squid_owners)
        route=prefix.actions(state,dealt)
        self.assertNotIn(6,[e.seat for e in route])
        self.assertEqual([e.seat for e in route[-2:]],[3,2])
        tracker=SimpleNamespace(collected={"preflop":24},balanced={"preflop":(state.contributions,state.stacks)})
        replay=LiveG54._ledger(state,tracker,route,set(dealt))
        self.assertNotIn("binding_error",replay)
        self.assertNotIn("6",replay["stacks"])
        replay.update(game="classic-squid",hero_seat=1,frame=7,blinds=[3,6],hand_id=state.hand_id,
                      state_version=state.revision,panel_route=[asdict(a) for a in route],
                      squid_counter_evidence=dict(frame=7,accepted=2,raw={"value":2},
                          badges218={"6":asdict(f.o.fields["squid.seat.6"])}))
        attach(state,replay,packet)
        current,report=resolve(state,replay,dealt,6)
        self.assertEqual(report["status"],"verified",report)
        self.assertIn(owner,current.round.holders & current.round.away)
        self.assertEqual(current.count,9)
        self.assertNotIn(6,current.dealt)
        replay["dynamic164"]["away245"]["6"]=packet["seats"]["2"]
        self.assertIsNone(resolve(state,replay,dealt,6)[0])
        # Even resealing the wrong beneficiary cannot make them an absent winner.
        attach(state,replay,replay["dynamic164"])
        self.assertIsNone(resolve(state,replay,dealt,6)[0])

    def test_board_confirmation_does_not_establish_an_unseen_action(self):
        prev,now,context,board,ttl=flop()
        self.assertTrue(completed(prev,now,context,board,ttl))
        samples=reveal()
        samples[1]=(1,prev,samples[1][2])
        samples[2]=(2,now,samples[2][2])
        self.assertEqual(flop_boundary(samples),"observed_first_check242")
        samples[-1][1].fields["hand.action_labels"]=Field((None,)*9,1)
        self.assertIsNone(flop_boundary(samples))
        now.fields["board.2"]=Field("Js",.99)
        self.assertFalse(completed(prev,now,context,board,ttl))
