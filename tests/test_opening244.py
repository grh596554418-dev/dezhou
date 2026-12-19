from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

from poker_ai_pro.live_g54 import LivePrefix, LiveG54, opening_raise244
from poker_ai_pro.seat_rules import positions_by_seat, after, blind_seats
from poker_ai_pro.state import TableState


def opening(dealer,waiting):
    dealt=positions_by_seat(dealer,set(range(1,10))-{waiting})
    sb,bb=blind_seats(dealer,dealt)
    prefix=LivePrefix()
    prefix.hand="table:1"
    wagers={sb:3,bb:6}
    labels={}
    if dealer==8:
        wagers[5]=45
        labels[5]="raise"
    def add(seat=None,label=None,amount=None):
        frame=len(prefix.rows)
        if seat:
            labels[seat]=label
            if amount:
                wagers[seat]=amount
        stacks=tuple((2400 if frame>=2 else 0) if i==waiting else 3000-wagers.get(i,0)
                     for i in range(1,10))
        prefix.rows.append(dict(frame=frame,street="preflop",board=(),identity230=("t",dealer),
                                epochs230=(1,)*9,capture_ns=100*frame,ttl_ns=500,
                                collected=24,pot=24+sum(wagers.values()),
                                contributions=tuple(wagers.get(i,0) for i in range(1,10)),
                                action_labels=tuple(labels.get(i) for i in range(1,10)),
                                auto_play=(False,False,True)+(False,)*6,
                                stack_candidates=stacks,direct209=stacks))
    add()
    add()
    if dealer==3:
        for seat in (9,8,7,5):
            add(seat,"call",6)
    add(4,"raise",168 if dealer==8 else 48)
    add()
    add(2,"fold")
    return prefix,dealt


class Opening244(TestCase):
    def test_eight_dealt_waiting_seat_excluded_and_automatic_fold(self):
        for dealer,waiting,cost,expected in ((8,9,168,[5,4,3,2]),(3,6,42,[9,8,7,5,4,3,2])):
            prefix,dealt=opening(dealer,waiting)
            row=prefix.rows[-1]
            state=TableState(1,"ok",hand_id=prefix.hand,dealer=dealer,street="preflop",
                             hero_to_act=True,hero_cards=("9c","2s"),visible_cards=(),seats=(True,)*9,
                             stacks=row["stack_candidates"],pot=row["pot"],contributions=row["contributions"])
            route=prefix.actions(state,dealt)
            self.assertEqual([a.seat for a in route],expected)
            self.assertEqual([a.kind for a in route[-2:]],["fold","fold"])
            tracker=SimpleNamespace(collected={"preflop":24},balanced={"preflop":(state.contributions,state.stacks)})
            with TemporaryDirectory() as tmp:
                result=LiveG54(Path(tmp)/"none.db","3/6","standard").evaluate(
                    state,tracker=tracker,route=route,positions=dealt,identities=(),source="c"*64,
                    frame=row["frame"],log_path=Path(tmp)/"events.jsonl")
            self.assertEqual(result["ledger_status"],"READY",result.get("failure_reason"))
            self.assertEqual([a["additional_cost"] for a in result["legal_actions"] if a["action_type"]=="CALL"],[cost])
            self.assertNotIn(waiting,result["input_snapshot"]["replay"]["participants215"]["dealt"])

    def test_open_must_be_unique_reconciled_and_continuous(self):
        prefix,dealt=opening(8,9)
        a,b=prefix.rows[:2]
        def check(rows,players=dealt):
            return opening_raise244(rows,after(8,players),7,6,3)
        self.assertIsNone(check([a]))
        self.assertIsNone(check([a,b],range(1,10)))
        for edit in (dict(capture_ns=700),dict(epochs230=(2,)*9),dict(exclude230=True),
                     dict(identity230=("t",1)),dict(direct209=(None,)*9)):
            self.assertIsNone(check([a,dict(b,**edit)]))
        for edit in (dict(pot=77),dict(action_labels=(None,)*9),
                     dict(contributions=(0,0,0,0,39,6,3,0,6)),
                     dict(contributions=(0,0,0,45,0,6,3,0,0),
                          action_labels=(None,)*3+("raise",)+(None,)*5)):
            self.assertIsNone(check([dict(a,**edit),dict(b,**edit)]))
