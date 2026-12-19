from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

from poker_ai_pro.g54_offline_tree import evaluate
from poker_ai_pro.live_g54 import LiveG54, LivePrefix
from poker_ai_pro.offline_review.ranges import RouteAction
from poker_ai_pro.seat_rules import positions_by_seat
from poker_ai_pro.state import TableState


class Folded217(TestCase):
    def setUp(self):
        self.bets = (6,6)+(0,)*7
        self.state = TableState(1,"ok",hand_id="test",dealer=3,street="preflop",
                                seats=(True,)*9,contributions=self.bets,stacks=(100,100)+(None,)*7,
                                pot=39,hero_to_act=True,hero_cards=("Ah","Ac"),visible_cards=())
        self.route = [RouteAction("preflop",s,"fold",None,36,f"{i}:{i}:action_text",i)
                      for i,s in enumerate(range(9,2,-1),1)]
        self.route.append(RouteAction("preflop",2,"call",3,36,"8:8:action_text",8))

    def play(self,state,route=None,evidence=None):
        tracker = SimpleNamespace(collected={"preflop":27}, balanced={"preflop":(state.contributions,state.stacks)})
        with TemporaryDirectory() as tmp:
            game = LiveG54(Path(tmp)/"unused","3/6","standard")
            game.contexts[("c"*64,10)] = {"game":"standard","blinds":[3,6]}
            return game.evaluate(state,tracker=tracker,route=self.route if route is None else route,
                                 positions=positions_by_seat(3,range(1,10)),identities=(),source="c"*64,
                                 frame=10,log_path=Path(tmp)/"d.jsonl",folded_stacks=evidence)

    def test_seven_missing_wrong_or_zero_balances_never_set_live_depth(self):
        comparisons=[]
        for value in (None,0,100,88888):
            state=replace(self.state,stacks=(100,100)+(value,)*7)
            result=self.play(state)
            self.assertEqual(result["ledger_status"],"READY",result.get("failure_reason"))
            record=result["input_snapshot"]["replay"]
            self.assertEqual(record["observed_panel_stacks"][2],value)
            self.assertEqual(record["strategy_context_status"],"FOLDED_BALANCE_NOT_EXACT")
            self.assertEqual(len(record["folded217"]),7)
            self.assertEqual(record["participants215"]["contenders"],[1,2])
            self.assertEqual(record["action_reconciliation87"]["expected_pot"],39)
            sim=evaluate(result,samples=12,seed=217,baseline73=True)
            comparisons.append((result["legal_actions"],sim["actions"]))
        self.assertTrue(all(item==comparisons[0] for item in comparisons))

    def test_history_before_fold_wins_over_post_fold_noise(self):
        p=LivePrefix()
        p.hand=self.state.hand_id
        p.rows=[dict(frame=i,street="preflop",contributions=self.bets,
                     stack_candidates=(100,100,amount)+(None,)*6)
                for i,amount in ((5,123),(6,123),(7,55),(8,80))]
        state=replace(self.state,stacks=(100,100,80)+(None,)*6)
        result=self.play(state,evidence=p.stack_evidence(state,self.route))
        snap=result["input_snapshot"]
        self.assertEqual(snap["state"]["stacks"][2],123)
        self.assertTrue(snap["replay"]["folded217"]["3"]["exact"])

    def test_prior_raise_does_not_use_later_fold_lower_bound_as_depth(self):
        route=[RouteAction("preflop",9,"raise",18,36,"1:1:action_text",1)]
        route.extend(RouteAction("preflop",s,"fold",None,54,f"{i}:{i}:action_text",i)
                     for i,s in enumerate(range(8,1,-1),2))
        comparisons=[]
        for n in (None,10,1000):
            evidence={} if n is None else {3:dict(basis="confirmed_same_hand_stack_before_cost_free_fold",
                                                    amount=n,frames=[5,6,7])}
            for post in (None,0,88888):
                state=replace(self.state,stacks=(15,)+(post,)*7+(1000,),
                              contributions=(6,3)+(0,)*6+(18,),pot=54)
                sim=evaluate(self.play(state,route,evidence),samples=50,seed=217,baseline73=True)
                audit=sim["ranges"][9]
                context=audit["route"][0]["preflop"]
                if n!=1000:
                    self.assertNotIn("sizing76",context)
                    self.assertNotIn("matchable",context)
                comparisons.append((audit["updated_mass"],sim["actions"]))
        self.assertTrue(all(x==comparisons[0] for x in comparisons))

    def test_missing_active_no_action_or_unbalanced_money_still_blocks(self):
        for state,route in ((replace(self.state,stacks=(100,)+(None,)*8),self.route),
                            (replace(self.state,pot=38),self.route),
                            (replace(self.state,seats=(True,True)+(False,)*7),self.route[1:]),
                            (self.state,[RouteAction("preflop",None,"unknown")]+self.route),
                            (self.state,self.route+[self.route[0]])):
            self.assertNotEqual(self.play(state,route)["ledger_status"],"READY")

    def test_cannot_fold_after_all_in_or_short_call(self):
        conflict={3:dict(amount=None,frames=[7],basis="prior_all_in_conflict")}
        self.assertNotEqual(self.play(self.state,evidence=conflict)["ledger_status"],"READY")
        route = [RouteAction("preflop",9,"call",2,None,"0:0:action_text")]+[
            replace(a,pot_before=None) for a in self.route]
        state=replace(self.state,pot=41,contributions=self.bets[:-1]+(2,))
        self.assertNotEqual(self.play(state,route)["ledger_status"],"READY")
