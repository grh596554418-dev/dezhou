import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from poker_ai_pro.live_g54 import LiveG54, LivePrefix, opening_prefix
from poker_ai_pro.offline_review.ranges import RouteAction
from poker_ai_pro.state import TableState


class LiveG54Tests(TestCase):
    def test_flat_opening_reconstructs_only_unique_calls_and_folds(self):
        order = [2, 1, 9, 8, 7, 6, 5, 4, 3]
        row = dict(frame=1, street="preflop", collected=27, pot=48,
                   contributions=(6, 3, 0, 0, 0, 0, 0, 6, 6),
                   action_labels=(None, None, None, None, None, "fold", "fold", "call", "call"))
        actions = opening_prefix(row, order, 2, 1)
        self.assertEqual([(a.seat, a.kind, a.amount) for a in actions],
                         [(9,"call",6),(8,"call",6),(7,"fold",None),(6,"fold",None)])
        self.assertEqual([a.pot_before for a in actions], [36,42,48,48])
        self.assertIsNone(opening_prefix(dict(row,pot=57), order, 2, 1))
        self.assertIsNone(opening_prefix(dict(row,collected=36,pot=57), order, 2, 1))
        gap = list(row["action_labels"]);gap[6] = None
        self.assertIsNone(opening_prefix(dict(row,action_labels=gap), order, 2, 1))
        gap = list(row["action_labels"]);gap[8] = "raise"
        self.assertIsNone(opening_prefix(dict(row,action_labels=gap), order, 2, 1))

    def test_hidden_folded_stack_is_bound_to_same_hand_and_two_confirmed_frames(self):
        prefix = LivePrefix()
        prefix.hand = "same"
        prefix.rows = [dict(frame=frame, street="preflop", contributions=(0,)*9,
                            stack_candidates=(None,)*6+(value,None,None))
                       for frame,value in ((580,1599),(581,1599),(582,None))]
        state = TableState(1,"ok",hand_id="same",street="preflop", stacks=(None,)*9)
        route = (RouteAction("preflop",7,"fold",evidence="582:582:action_text"),)
        self.assertEqual(prefix.folded_stack_evidence(state,route)[7]["amount"],1599)
        self.assertEqual(prefix.folded_stack_evidence(replace(state,hand_id="next"),route),{})
        prefix.rows[-1]["stack_candidates"] = (None,)*6+(1605,None,None)
        self.assertEqual(prefix.folded_stack_evidence(state,route),{})

    def test_binding_and_identity_recalculation_keep_formal_gateway(self):
        bets = (0, 0, 0, 0, 0, 0, 0, 6, 3)
        state = TableState(1, "ok", hand_id="hand-A", street="preflop", dealer=1,
                           hero_cards=("As", "Ks"), visible_cards=(), pot=18,
                           seats=(True, False, False, False, False, False, False, True, True),
                           contributions=bets, stacks=(997, None, None, None, None, None, None, 991, 994),
                           hero_to_act=True)
        tracker = SimpleNamespace(balanced={"preflop": (bets, ())}, collected={"preflop": 9})
        runner = LiveG54("unused-in-fixture.sqlite", "3/6", "classic-squid")
        with TemporaryDirectory() as folder:
            path = Path(folder) / "decisions.jsonl"
            kwargs = dict(tracker=tracker, route=(), positions={1: "BTN", 8: "BB", 9: "SB"},
                          source="a"*64, frame=0, log_path=path, scope="recording")
            empty = SimpleNamespace(name=None, player=None)
            for name, id in (("first", 2), ("corrected", 7)):
                identified = (empty,)*7 + (SimpleNamespace(name=name, player=id), empty)
                profile = SimpleNamespace(metrics=(("pfr", None, 2, 15),), reveals=())
                with patch("poker_ai_pro.live_g54.history_by_id", return_value={id: {
                        "status": "PASSED_TO_ENGINE", "opportunities": profile.metrics, "modeled_reveals": ()}}):
                    result = runner.evaluate(state, identities=identified, **kwargs)
                self.assertEqual(result["decision_status"], "STRATEGY_NODE_NOT_FOUND")
                self.assertEqual(result["ledger_status"], "READY")
                self.assertEqual(len(result["legal_actions"]), 4)
                self.assertIsNone(result["selected_action"])
                self.assertEqual(result["conditioning"]["seats"]["8"]["status"], "TRANSMITTED_NOT_USED")
            kwargs["route"] = (RouteAction("preflop", None, "unknown", evidence="unreadable"),)
            result = runner.evaluate(replace(state, revision=2, hand_id="hand-B"), identities=(), **kwargs)
            self.assertEqual(result["decision_status"], "STATE_INCOMPLETE")
            self.assertIsNone(result["selected_action"])
            self.assertIsNone(runner.evaluate(replace(state, hero_to_act=False), identities=(), **kwargs))
            first, corrected, next_hand = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual([row["input_snapshot"]["replay"]["reviewed_player_ids"]
                              for row in (first, corrected, next_hand)], [{"8": 2}, {"8": 7}, {}])
            self.assertNotEqual(first["input_snapshot_hash"], corrected["input_snapshot_hash"])
            self.assertEqual(next_hand["hand_id"], "hand-B")
