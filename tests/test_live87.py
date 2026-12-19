"""End-to-end simultaneous actions, timing boundaries and ledger checks."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

from poker_ai_pro.live_g54 import LiveG54, LivePrefix
from poker_ai_pro.observation import Field, Observation
from poker_ai_pro.seat_rules import positions_by_seat
from poker_ai_pro.state import TableState


POSITIONS = positions_by_seat(3, range(1,6))


def add(prefix, index, amounts, labels, *, stamp=None, hand="demo", street="preflop",
        collected=None, mismatch=0, hidden=None, last=False):
    bets = tuple(amounts)+(0,)*4
    budget = 500 if street=="preflop" else 494
    stacks = tuple(None if s == hidden else budget-b for s,b in enumerate(amounts,1))+(None,)*4
    unit = prefix.unit
    if collected is None:
        collected = unit*5
    fields = {"pot.collected":Field(collected,.95),
              "hand.action_labels":Field(tuple(labels)+(None,)*4,.96)}
    obs = Observation(f"raw:{index}","desktop",index*100_000_000 if stamp is None else stamp,"layout",fields)
    state = TableState(index,"ok",evidence=obs.frame_id,hand_id=hand,dealer=3,street=street,
                       hero_to_act=last,hero_cards=("Ah","Ac"),
                       visible_cards=() if street=="preflop" else ("Js","5s","Tc"),
                       seats=(True,)*5+(False,)*4,stacks=stacks,
                       contributions=bets,pot=collected+sum(bets)+mismatch)
    prefix.capture(index,obs,state)
    return state


def posts(unit=3):
    p = LivePrefix(unit)
    add(p,10,(2*unit,unit,0,0,0),(None,)*5)
    return p


class Live87(TestCase):
    def test_same_frame_call_raise_or_raise_call_and_small_blind_topup(self):
        for unit in (2,3):
            for first in ("call","raise"):
                prefix = posts(unit)
                first_money = 2*unit if first=="call" else 6*unit
                second = "raise" if first=="call" else "call"
                state = add(prefix,11,(2*unit,6*unit,0,6*unit,first_money),
                            (None,"call","fold",second,first),last=True)
                route = prefix.actions(state,POSITIONS)
                self.assertEqual([(a.seat,a.kind,a.amount) for a in route],
                                 [(5,first,first_money),(4,second,6*unit),(3,"fold",None),(2,"call",5*unit)])
                self.assertTrue(all("rapid87_stack_pot_from_10" in a.evidence for a in route))
                self.assertEqual([a.pot_before for a in route],
                                 [8*unit,8*unit+first_money,14*unit+first_money,14*unit+first_money])
                tracker = SimpleNamespace(collected={"preflop":5*unit},
                                          balanced={"preflop":(state.contributions,state.stacks)})
                with TemporaryDirectory() as tmp:
                    runner = LiveG54(Path(tmp)/"none.db",f"{unit}/{2*unit}","standard")
                    result = runner.evaluate(state,tracker=tracker,route=route,positions=POSITIONS,identities=(),
                                             source="c"*64,frame=11,log_path=Path(tmp)/"events.jsonl")
                self.assertEqual(result["ledger_status"],"READY",result.get("failure_reason"))
                replay = result["input_snapshot"]["replay"]
                check = replay["action_reconciliation87"]
                self.assertEqual(check["difference"],0)
                self.assertEqual(check["expected_pot"],state.pot)
                self.assertEqual(check["streets"][0]["expected"],list(state.contributions))
                self.assertEqual(replay["actions"][-1]["amount"],5*unit)
                wrong = (replace(route[0],pot_before=1), *route[1:])
                self.assertIn("binding_error",runner._ledger(state,tracker,wrong,set(POSITIONS),unit))

    def test_no_bridging_timing_break_and_clear_on_new_hand(self):
        for stamp in (1_000_000_000,999_999_999,3_000_000_000):
            prefix = posts()
            state = add(prefix,11,(6,3,0,18,18),(None,None,None,"call","raise"),stamp=stamp)
            self.assertTrue(prefix.blocked_reason)
            self.assertEqual(prefix.actions(state,POSITIONS)[0].kind,"unknown")
            self.assertEqual(prefix.stack_evidence(state,()),{})
            state = add(prefix,12,(6,3,0,0,0),(None,)*5,hand="new")
            self.assertIsNone(prefix.blocked_reason)
            self.assertEqual(prefix.actions(state,POSITIONS),())
        prefix.mark_gap("worker")
        prefix.mark_gap("other")
        self.assertEqual(prefix.blocked_reason,"worker")

    def test_skip_uncertain_frames_never_invent_movements_or_refunds(self):
        for index,kwargs in ((12,{}),(11,dict(mismatch=1)),(11,dict(hidden=5))):
            prefix = posts()
            state = add(prefix,index,(6,3,0,18,18),(None,None,None,"call","raise"),**kwargs)
            self.assertEqual(prefix.actions(state,POSITIONS)[0].kind,"unknown")
        prefix = posts()
        state = add(prefix,11,(6,3,0,0,24),(None,None,None,None,"raise"))
        self.assertEqual(prefix.actions(state,POSITIONS)[0].amount,24)
        # A partial return cannot silently rewrite the previous raise.
        state = add(prefix,12,(6,3,0,0,18),(None,None,None,None,"raise"))
        self.assertEqual(prefix.actions(state,POSITIONS)[0].kind,"unknown")

    def test_live_equal_price_ties_and_correct_street_pot(self):
        prefix = posts()
        add(prefix,11,(6,6,6,6,6),(None,"call","call","call","call"))
        add(prefix,12,(6,6,6,6,6),("check",None,None,None,None))
        add(prefix,13,(0,0,0,0,0),(None,)*5,street="flop",collected=45)
        state = add(prefix,14,(15,15,0,0,0),("call","bet",None,None,None),street="flop",collected=45)
        route = prefix.actions(state,POSITIONS)
        self.assertEqual([(a.seat,a.kind) for a in route[:5]],
                         [(5,"call"),(4,"call"),(3,"call"),(2,"call"),(1,"check")])
        self.assertEqual([(a.seat,a.kind,a.pot_before) for a in route[5:]],
                         [(2,"bet",45),(1,"call",60)])
