from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

from poker_ai_pro.replay_actions import observed_route
from poker_ai_pro.live_g54 import LiveG54
from poker_ai_pro.offline_review.fields241 import explanation
from tests.test_live87 import add, posts, POSITIONS


def allin():
    rows = []
    for frame, (wager, call, label) in enumerate(((0,0,None),(0,0,"check"),(1158,0,None),(1158,1158,None))):
        stacks = (2168,4778-call,2662,1158-wager,867,2012,526,3177,970)
        rows.append(dict(frame=frame,capture_ns=frame*50,ttl_ns=100,street="flop",board=("6c","5c","Ah"),
                         collected=393,pot=798+wager+call,identity230=("table",5),epochs230=(1,)*9,
                         action_labels=(None,"call" if call else None,"fold",label,"raise","bet","fold","fold","check"),
                         contributions=(0,call,0,wager,270,135,0,0,0),stack_candidates=stacks,
                         direct209=stacks[:3]+(None if wager else 1158,)+stacks[4:],
                         all_in220=(4,) if wager else (),folded217=(3,7,8)))
    return rows


def decision():
    prefix = posts()
    old = add(prefix,11,(6,6,0,6,6),(None,"call","fold","call","call"))
    add(prefix,12,(6,6,0,6,6),("check",None,None,None,None))
    add(prefix,13,(0,)*5,(None,)*5,street="flop",collected=42)
    state = add(prefix,14,(0,15,0,0,0),(None,"bet",None,None,None),street="flop",collected=42,last=True)
    tracker = SimpleNamespace(collected={"preflop":15,"flop":42},
                              balanced={"preflop":(old.contributions,old.stacks),
                                        "flop":(state.contributions,state.stacks)})
    return state,tracker,prefix.actions(state,POSITIONS)


class Money243(TestCase):
    def test_checked_then_all_in_then_call(self):
        actions = observed_route(allin(),5,recover_unlabeled=True)["actions"]
        self.assertEqual([(a["seat"],a["kind"],a["amount"]) for a in actions[-2:]],
                         [(4,"raise",1158),(2,"call",1158)])
        self.assertEqual(actions[-2]["basis"],"all_in_debit243")

    def test_all_in_requires_complete_debit_and_continuity(self):
        for change in (dict(all_in220=()),dict(pot=1955),dict(capture_ns=500),dict(exclude230=True),
                       dict(identity230=("new",)),dict(epochs230=(2,)*9),dict(board=("6c","5c","As")),
                       dict(stack_candidates=(10,)*9),dict(folded217=(3,4,7,8))):
            rows = allin()[:3]
            rows[-1].update(change)
            actions = observed_route(rows,5,recover_unlabeled=True)["actions"]
            self.assertFalse(any(a["kind"]=="raise" and a["seat"]==4 for a in actions),change)

    def test_history_is_simulation_only_with_original_snapshot_preserved(self):
        state,tracker,route = decision()
        with TemporaryDirectory() as tmp:
            result = LiveG54(Path(tmp)/"none.db","3/6","standard").evaluate(
                state,tracker=tracker,route=route,positions=POSITIONS,identities=(),
                source="c"*64,frame=14,log_path=Path(tmp)/"events.jsonl")
        self.assertEqual(result["ledger_status"],"READY",result.get("failure_reason"))
        replay = result["input_snapshot"]["replay"]
        self.assertTrue(replay["history243"]["simulation_only"])
        self.assertEqual(replay["action_reconciliation87"]["difference"],3)
        self.assertIn("54",explanation(replay))
        self.assertEqual([a["additional_cost"] for a in result["legal_actions"] if a["action_type"]=="CALL"],[15])
        self.assertEqual((state.pot,tracker.collected["flop"]),(57,42))

    def test_only_folded_past_wager_discrepancy_can_be_projected(self):
        for street,seat in (("preflop",3),("preflop",2),("flop",3),("flop",2)):
            state,tracker,route = decision()
            amounts,stacks = tracker.balanced[street]
            amounts = list(amounts)
            amounts[seat-1] += 3
            tracker.balanced[street] = tuple(amounts),stacks
            result = LiveG54._ledger(state,tracker,route,set(POSITIONS))
            self.assertEqual("binding_error" not in result,(street,seat)==("preflop",3))

    def test_no_current_conflict_or_missing_street(self):
        state,tracker,route = decision()
        for s in (replace(state,pot=60),replace(state,hero_to_act=False)):
            self.assertIn("binding_error",LiveG54._ledger(s,tracker,route,set(POSITIONS)))
        tracker.balanced.pop("preflop")
        self.assertIn("binding_error",LiveG54._ledger(state,tracker,route,set(POSITIONS)))
