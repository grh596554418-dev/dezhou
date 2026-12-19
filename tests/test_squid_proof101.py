"""Post-ledger single-obscured hero badge recovery without changing raw reads."""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

from poker_ai_pro.g54.p1_engine import bind_input
from poker_ai_pro.g54.state import TableState
from poker_ai_pro.squid_proof101 import capture, validate
from poker_ai_pro.live_g54 import LiveG54, RouteAction
from poker_ai_pro.observation import Field
from poker_ai_pro.state import StateTracker
from tests.test_state86 import action


ALL=tuple(range(1,10))


def example(*, unit=3, held=False):
    tracker = StateTracker(require_table_id=False,game="classic-squid",ante=unit)
    for n in (1,2):
        obs = replace(action(n),frame_id=f"desktop:{n}",source_id="desktop")
        fields = obs.fields
        fields["squid.remaining"] = Field(5 if held else 6,.9,reason="squid_icon_contrast_digit")
        fields["pot.total"] = Field(18*unit,.9)
        fields["pot.collected"] = Field(9*unit,.9)
        fields["hero.call_cost"] = Field(6*unit,.9)
        fields["hand.action_labels"] = Field((None,"fold","raise","fold")+(None,)*5,.9)
        fields["hand.settlement_banner"] = Field(False,.93,reason="no_settlement_caption")
        for seat,amount in [(3,6*unit),(6,unit),(5,2*unit)]:
            fields[f"seat.{seat}.bet"] = Field(amount,.9)
        state = tracker.apply(obs)
    route = tuple(RouteAction("preflop",s,k,amt,pot,f"2:2:{k}") for s,k,amt,pot in [
        (4,"fold",None,12*unit),(3,"raise",6*unit,12*unit),(2,"fold",None,18*unit)])
    from poker_ai_pro.seat_rules import positions_by_seat
    pos=positions_by_seat(7,set(range(1,10)))
    with TemporaryDirectory() as folder:
        path = Path(folder)
        live = LiveG54(path/"unused", f"{unit}/{unit*2}", "classic-squid")
        record = live.evaluate(state,tracker=tracker,route=route,positions=pos,identities=(),
                               source="b"*64,frame=2,log_path=path/"log.jsonl",scope="desktop",observation=obs)
    return record,obs


class Badge101(TestCase):
    def test_real_live_ledger_and_immutable_replay(self):
        for unit in (2,3):
            for held in (False,True):
                result,obs=example(unit=unit,held=held)
                self.assertEqual(result["ledger_status"],"READY")
                snap=result["input_snapshot"]
                state=TableState(**snap["state"])
                replay=snap["replay"]
                self.assertEqual(replay["squid_evidence86"]["reason"],"nine_dealt_unconfirmed")
                self.assertIsNone(state.squid_owners[0])
                self.assertIsNone(replay["observed_squid"]["ownership"][0])
                self.assertIsNone(obs.fields["squid.seat.1"].value)
                old=deepcopy((result,obs))
                bound=bind_input(state,replay)
                proof=validate(state,replay,bound.ledger.dealt)
                self.assertEqual(proof["value"],"present" if held else "absent")
                self.assertEqual(proof["counter"]+proof["owners"].count("present"),8)
                self.assertEqual(proof["raw_owners"],list(state.squid_owners))
                self.assertEqual(proof["evidence"],obs.frame_id)
                decoded=json.loads(json.dumps(snap))
                self.assertEqual(validate(SimpleNamespace(**decoded["state"]),decoded["replay"],ALL),proof)
                self.assertEqual(capture(state,replay,obs,ALL),replay)
                legacy={k:v for k,v in replay.items() if k not in (
                    "squid_proof101","squid_counter_evidence","squid_evidence86")}
                old_replay=capture(state,legacy,obs,ALL)
                self.assertEqual(validate(state,old_replay,ALL)["value"],proof["value"])
                self.assertNotIn("squid_proof101",legacy)
                self.assertEqual((result,obs),old)

    def test_reject_unknown_conflict_non_nine_transition_and_unbound_money(self):
        result,obs=example()
        snap=result["input_snapshot"]
        state=TableState(**snap["state"])
        replay=snap["replay"]
        def reject(o=obs, s=state, p=replay, dealt=ALL):
            self.assertNotIn("squid_proof101",capture(s,p,o,dealt))
        for key,bad in [
            ("squid.seat.2",Field(reason="badge_unconfirmed")),
            ("squid.seat.1",Field(reason="badge_unconfirmed")),
            ("squid.seat.3",Field("present",.7,reason="exposed_squid_head")),
            ("squid.seat.4",Field("absent",.9,reason="not_direct")),
            ("squid.remaining",Field(6,.99,reason="unknown")),
            ("squid.remaining",Field(5,.99,reason="squid_icon_contrast_digit")),
            ("hero.to_act",Field(False,.9)),("seat.8.occupied",Field(None,.8)),
            ("seat.7.not_dealt",Field(True,.9)),("identity.room_change",Field(True,.9)),
            ("hand.settlement_banner",Field(True,.9)),("hand.settlement_banner",Field()),
            ("hand.squid_settlement_animation",Field(True,.9)),
            ("hand.external_transfers",Field([10,-10],.9)),("seat.3.bet",Field(15,.9)),
            ("pot.total",Field(45,.9)),("dealer",Field(8,.9)),("hero.2",Field("Jd",.9)),
            ("board.1",Field("Jd",.9)),("surface",Field("lobby",.99))]:
            with self.subTest(field=key):
                reject(replace(obs,fields={**obs.fields,key:bad}))
        altered = deepcopy(replay)
        altered["squid_evidence86"]["reason"]="holder_conflict"
        reject(p=altered)
        for ids in (ALL[:-1],(*ALL[:-1],8),[True,*ALL[1:]]):
            reject(dealt=ids)
        for key,value in [("hero_seat",True),("binding_error","unbound"),("source_sha256","bad"),
                          ("game","standard"),("frame",10),("actions",[]),("hand_id","desktop:3")]:
            reject(p={**replay,key:value})
        reject(o=replace(obs,frame_id="desktop:3"))
        reject(o=replace(obs,source_id="other"))
        reject(o=replace(obs,capture_ns=state.valid_until_ns))
        reject(s=replace(state,actor=True))
        # Merely erasing the visible count cannot repair a contradictory state.
        reject(s=replace(state,squid_remaining=2))

    def test_same_hand_direct_disagreement_remains_a_veto(self):
        _,obs=example()
        tracker=StateTracker(require_table_id=False,game="classic-squid",ante=3)
        fields={**obs.fields,"identity.table_id":Field("111111",.9)}
        for i in (1,2,3):
            now=fields.copy()
            if i<3:
                # Previously the hero held a squid and seat 2 did not.
                now["squid.seat.1"]=Field("present",.86,reason="visible_bottom_avatar_badge")
                now["squid.seat.2"]=Field("absent",.86,reason="clear_exposed_squid_area")
            state=tracker.apply(replace(obs,fields=now,frame_id=f"desktop:{i}",capture_ns=i*500_000_000))
        self.assertIsNone(state.squid_owners[0])
        self.assertEqual(tracker.squid_evidence86["reason"],"holder_conflict")
        self.assertEqual(tracker.squid_evidence86["conflict_frame"],"desktop:2")

        for i in (4,5,6):
            now = fields.copy()
            if i == 5:
                now["squid.remaining"] = Field()
            state = tracker.apply(replace(obs,fields=now,frame_id=f"desktop:{i}",capture_ns=i*500_000_000))
            self.assertIsNone(state.squid_owners[0])
            if i != 5:
                self.assertEqual(tracker.squid_evidence86["reason"],"holder_conflict")
                self.assertEqual(tracker.squid_evidence86["conflict_frame"],"desktop:2")
                self.assertFalse(tracker.squid_evidence86["recoveries"])
        # A coherent, direct read of all nine marks can resolve the conflict.
        clear = {**fields,"squid.seat.1":Field("absent",.86,reason="visible_bottom_avatar_badge")}
        tracker.apply(replace(obs,fields=clear,frame_id="desktop:7",capture_ns=3_500_000_000))
        self.assertIsNone(tracker.squid_conflict101)
        state = tracker.apply(replace(obs,fields=fields,frame_id="desktop:8",capture_ns=4_000_000_000))
        self.assertEqual(state.squid_owners[0],"absent")
        self.assertEqual(tracker.squid_evidence86["reason"],"same_hand_hero_badge")

    def test_new_hand_can_release_counter_conflict(self):
        tracker=StateTracker(require_table_id=False,game="classic-squid",ante=3)
        for i in (1,2,3):
            obs=action(i)
            if i<3:
                obs.fields["squid.remaining"]=Field(2,.86,reason="squid_icon_contrast_digit")
            state=tracker.apply(obs)
        self.assertEqual(tracker.squid_evidence86["reason"],"counter_badge_conflict")
        self.assertIsNone(state.squid_owners[0])
        from tests.test_squid86 import view
        for i in (4,5):
            obs=view(i,(1,),button=6,room=None)
            obs.fields["squid.seat.1"]=Field(reason="bottom_badge_covered_by_controls")
            tracker.apply(obs)
        self.assertIsNone(tracker.squid_conflict101)
        self.assertEqual(tracker.squid_evidence86["reason"],"one_obscured_conservation")

    def test_display_same_frame_only_no_raw_write_or_one_frame_hold(self):
        from poker_ai_pro.offline_review.panel import panel_payload,display_text
        from poker_ai_pro.offline_review.readouts import StableReadings,ledger_badge,shown
        from poker_ai_pro.offline_review.review import Review
        result,obs=example(held=True)
        tracker=StateTracker(require_table_id=False,game="classic-squid",ante=3)
        tracker.apply(replace(obs,frame_id="desktop:1",capture_ns=500_000_000))
        payload=panel_payload(obs,tracker.apply(obs),Review("live_capture"))
        copy=deepcopy(payload)
        panel=ledger_badge(payload,result)
        stable=StableReadings()
        view=stable.update(panel["table_readings"])
        self.assertEqual(shown(view["seats"][0]["squid"]),"有（补）")
        self.assertIn("账本确认九人发牌",display_text("ledger",panel))
        self.assertIsNone(view["seats"][0]["squid"]["raw"]["value"])
        self.assertEqual(payload,copy)
        self.assertIs(ledger_badge(payload,dict(result,ledger_status="MISSING")),payload)
        next_obs=replace(obs,frame_id="desktop:3",capture_ns=1_500_000_000)
        current=panel_payload(next_obs,tracker.apply(next_obs),Review("live_capture"))
        self.assertIs(ledger_badge(current,result),current)
        reading=stable.update(current["table_readings"])["seats"][0]["squid"]
        self.assertIsNone(reading["value"])
        self.assertEqual(shown(reading),"待确认")

