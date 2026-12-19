from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

from poker_ai_pro.participants215 import snapshot, DisplayState, decision_snapshot
from poker_ai_pro.live_g54 import LiveG54
from poker_ai_pro.observation import Field, Observation
from poker_ai_pro.offline_review.ranges import RouteAction
from poker_ai_pro.state import TableState
from tests.test_live87 import posts, add, POSITIONS


class Participants215(TestCase):
    def setUp(self):
        self.state = TableState(1, "ok", evidence="desktop:1", hand_id="A", dealer=1,
                                seats=(True,)*9, stacks=(100,)*9, street="preflop",
                                contributions=(0,)*9)
        self.seats = range(1,10)
        self.obs = Observation("desktop:1", "desktop", 0, "layout", {})

    def test_nine_to_heads_up_preserves_round_including_departed(self):
        route = []
        players = list("abcdefghij")
        packet = dict(status="verified", hand_id="A", frame_id=self.state.evidence,
                      round=dict(players=players))
        for seat in range(9,2,-1):
            route.append(RouteAction("preflop",seat,"fold"))
            row = snapshot(self.state,self.seats,route,round_packet=packet)
            self.assertEqual(row["actors"],list(range(1,seat)))
            self.assertEqual(row["contenders"],row["actors"])
            self.assertEqual(row["dealt"],list(self.seats))
            self.assertEqual(row["round_players"],players)
        self.assertIsNone(snapshot(self.state,self.seats,route,round_packet=dict(packet, hand_id="B"))["round_players"])

    def test_all_in_contests_but_does_not_act(self):
        state = replace(self.state,stacks=(10,90,0)+(None,)*6)
        route = [RouteAction("preflop",3,"call",100)]
        row = snapshot(state,[1,2,3],route)
        self.assertEqual(row["contenders"],[1,2,3])
        self.assertEqual(row["actors"],[1,2])
        self.assertEqual(row["all_in"],[3])
        self.assertEqual(snapshot(state,[1,2,3],[])["statuses"][2],"unknown")

    def test_fold_then_act_is_not_a_confirmed_exit(self):
        route = [RouteAction("preflop",2,"fold"), RouteAction("flop",2,"call",20)]
        row = snapshot(self.state,self.seats,route)
        self.assertFalse(row["complete"])
        self.assertEqual(row["folded"],[])
        self.assertIn(2,row["contenders"])

    def test_legacy_membership_uses_round_proof_not_dealt_count(self):
        from tests.test_participation86 import sample, frame
        record = sample()
        payload = record["input_snapshot"]
        def read(seats):
            return decision_snapshot(SimpleNamespace(**payload["state"]),seats,[],payload["replay"])
        first = frame(record,1)
        self.assertIsNone(read(range(1,9))["round_players"])
        expected = [f"seat:{i}" for i in self.seats]
        self.assertEqual(read(self.seats)["round_players"],expected)
        frame(record,2,first)
        eight = read(range(1,9))
        self.assertEqual(eight["round_players"],expected)
        self.assertNotIn(9,eight["contenders"])
        payload["replay"]["round_evidence86"]["digest"] = "bad"
        self.assertIsNone(read(range(1,9))["round_players"])

    def test_no_folding_from_empty_hidden_or_incomplete_route(self):
        state = replace(self.state,seats=(True,False,None,True)+(False,)*5,stacks=(10,None,None)+(None,)*6)
        row = snapshot(state,[1,2,3],[])
        self.assertEqual(row["statuses"][:5],["active","unknown","unknown","not_dealt","empty"])
        self.assertEqual(row["contenders"],[1,2,3])
        route = [RouteAction("flop",2,"fold"),RouteAction("flop",None,"unknown")]
        row = snapshot(state,[1,2,3],route)
        self.assertEqual(row["folded"],[])
        self.assertFalse(row["complete"])

    def test_table_view_folds_across_streets_and_resets(self):
        view = DisplayState()
        labels = (None,"fold")+(None,)*7
        self.obs.fields["hand.auto_play"] = Field((True,)*9,.99)
        self.obs.fields["hand.action_labels"] = Field(labels,.4)
        self.assertEqual(view.update(self.state,self.seats,self.obs),["active"]*9)
        self.obs.fields["hand.action_labels"] = Field(labels,.95)
        self.assertEqual(view.update(self.state,self.seats,self.obs)[1],"folded")
        self.obs.fields.clear()
        for street in ("flop","turn","river"):
            self.assertEqual(view.update(replace(self.state,street=street),self.seats,self.obs)[1],"folded")
        self.assertEqual(view.update(replace(self.state,hand_id="B"),self.seats,self.obs),["active"]*9)

    def test_decision_replay_binds_actual_route(self):
        p = posts()
        state = add(p,11,(6,18,0,18,6),(None,"call","fold","raise","call"),last=True)
        track = SimpleNamespace(collected={"preflop":15},balanced={"preflop":(state.contributions,state.stacks)})
        with TemporaryDirectory() as tmp:
            runner = LiveG54(Path(tmp)/"none.db","3/6","standard")
            result = runner.evaluate(state,tracker=track,route=p.actions(state,POSITIONS),positions=POSITIONS,
                                     identities=(),source="c"*64,frame=11,log_path=Path(tmp)/"d.jsonl")
        self.assertEqual(result["ledger_status"],"READY")
        row = result["input_snapshot"]["replay"]["participants215"]
        self.assertEqual(row["contenders"],[1,2,4,5])
        view = DisplayState()
        obs = replace(self.obs,frame_id=state.evidence)
        view.update(state,POSITIONS,obs)
        self.assertEqual(view.adopt(row)[2],"folded")
        self.assertEqual(view.update(state,POSITIONS,obs)[2],"folded")
