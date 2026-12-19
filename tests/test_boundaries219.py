"""Exercise locked readings through the actual hand ledger and model verifier."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from poker_ai_pro.base73 import run
from poker_ai_pro.live_g54 import LiveG54,LivePrefix
from poker_ai_pro.observation import Field
from poker_ai_pro.offline_review.readouts import HandPositions,table_readings
from poker_ai_pro.offline_review.training_capture import display,estimate
from poker_ai_pro.state import StateTracker
from tests.test_state86 import action


class Boundaries219(TestCase):
    def setUp(self):
        folder=TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.log=Path(folder.name)/"decisions.jsonl"
        self.engine=LiveG54(self.log.with_suffix(".sqlite"),"3/6","classic-squid")
        self.tracker=StateTracker(require_table_id=False,panel_folds=True,ante=3,game="classic-squid")
        self.prefix=LivePrefix(3)
        self.positions=HandPositions(3)
        self.push(1)
        self.original=self.push(2)
        self.assertEqual(self.original.status,"ok")

    def push(self,n,*,hide=(),room="A",dealer=7,board=(),hero=("Qc","Kh"),banner=False,change=False):
        o=action(n,False)
        o=replace(o,source_id="desktop",frame_id=f"desktop:{n}")
        f=o.fields
        f.update({"table_id":Field(room,1),"dealer":Field(dealer,1),
                  "hand.settlement_banner":Field(banner,1),"identity.room_change":Field(change,1),
                  "hero.1":Field(hero[0],1),"hero.2":Field(hero[1],1)})
        if board:
            for i,card in enumerate(board,1):
                f[f"board.{i}"]=Field(card,1)
            f["pot.collected"]=Field(42,1)
            f["hero.call_cost"]=Field(0,1)
            for i in range(1,10):
                f[f"seat.{i}.bet"]=Field(0,1)
        for key in hide:
            f[key]=Field()
        original=deepcopy(o)
        state=self.tracker.apply(o)
        self.prefix.capture(n,o,state)
        self.seats=self.positions.update(table_readings(o,state))
        self.assertEqual(original,o)
        self.o=o
        return state

    def decision(self,state):
        route=self.prefix.actions(state,self.seats)
        record=self.engine.evaluate(state,tracker=self.tracker,route=route,positions=self.seats,
            identities=(),source="d"*64,frame=int(self.o.frame_id.split(":")[1]),scope="session",
            log_path=self.log,observation=self.o,folded_stacks=self.prefix.stack_evidence(state,route,self.seats))
        self.assertEqual(record["ledger_status"],"READY",record.get("failure_reason"))
        game=run(record,seed=219,samples=16,refine=False)
        decision=estimate(game,display,require_verified=True,snapshot=record["input_snapshot"])
        self.assertEqual(decision["status"],"ready",decision)
        self.assertEqual(decision["verify81"]["status"],"verified")
        return record["legal_actions"],[(r["action"],r["target"],r["total_ev"]) for r in game["actions"]]

    def test_actual_advice_survives_loss_of_dealer_and_both_cards(self):
        expected=self.decision(self.original)
        for n in (3,4):
            state=self.push(n,hide=("hero.1","hero.2","dealer"))
            self.assertEqual(state.hand_id,self.original.hand_id)
            self.assertEqual((state.dealer,state.hero_cards),(7,("Qc","Kh")))
            self.assertTrue({"hero.1","hero.2","dealer"} <= set(state.locked219))
            self.assertEqual(self.decision(state),expected)

    def test_table_change_and_incomplete_new_hand(self):
        for i in (3,4):
            state=self.push(i,room="B",hide=("hero.1","hero.2"))
            self.assertIsNone(state.hero_cards)
            self.assertNotEqual(state.hand_id,self.original.hand_id)

    def test_settlement_and_new_deal(self):
        self.push(3,banner=True)
        self.push(4,banner=True)
        self.assertIsNone(self.push(5,hide=("dealer","hero.1","hero.2")).hero_cards)
        self.push(6,dealer=6,hero=("8d","As"))
        new=self.push(7,dealer=6,hero=("8d","As"))
        self.assertNotEqual(new.hand_id,self.original.hand_id)
        self.assertEqual(new.hero_cards,("8d","As"))

    def test_gap_cannot_renew_old_evidence(self):
        for n in (7,8):
            state=self.push(n,hide=("dealer","hero.1","hero.2"))
            self.assertIsNone(state.hero_cards)
            self.assertFalse(state.hero_to_act)

    def test_turn_and_river_extend_only_confirmed_prefix(self):
        board=("2d","5s","7c","Ad","4s")
        self.push(3,board=board[:3])
        self.assertEqual(self.push(4,board=board[:3]).visible_cards,board[:3])
        for n,k in ((5,4),(7,5)):
            hidden=tuple(f"board.{i}" for i in range(1,k))
            self.push(n,board=board[:k],hide=hidden)
            new=self.push(n+1,board=board[:k],hide=hidden)
            self.assertEqual(new.hand_id,self.original.hand_id)
            self.assertEqual(new.visible_cards,board[:k])
        conflict=self.push(9,board=("6c",*board[1:]))
        self.assertFalse(conflict.hero_to_act)

    def test_missing_new_card_is_never_invented(self):
        for n in (3,4):
            state=self.push(n,board=("2d","5s","7c"),hide=("board.2",))
            self.assertFalse(state.hero_to_act)

    def test_partial_hand_conflict_cannot_mix_old_and_new_cards(self):
        state=self.push(3,hero=("2h","Kh"),hide=("hero.2",))
        self.assertIsNone(state.hero_cards)
        self.assertIsNone(self.push(4,hide=("hero.1","hero.2")).hero_cards)

    def test_room_change_even_when_table_text_did_not_change(self):
        first=self.push(3,change=True,hide=("dealer","hero.1","hero.2"))
        self.assertFalse(first.hero_to_act)
        self.assertIsNone(self.push(4,hide=("hero.1","hero.2")).hero_cards)

    def test_dealer_rotation_is_not_a_continuation(self):
        for n in (3,4):
            current=self.push(n,dealer=8,hide=("hero.1","hero.2"))
            self.assertIsNone(current.hero_cards)
            self.assertNotEqual(self.original.hand_id,current.hand_id)

    def test_no_bridge_over_gap_even_when_dealer_and_board_match(self):
        flop=("2d","5s","7c")
        self.push(3,board=flop)
        self.assertEqual(self.push(4,board=flop).hero_cards,("Qc","Kh"))
        for n in (8,9):
            current=self.push(n,board=flop,hide=("hero.1","hero.2"))
            self.assertIsNone(current.hero_cards)
            self.assertFalse(current.locked219)

    def test_hole_card_duplicate_on_new_board_is_never_advised(self):
        for n in (3,4):
            current=self.push(n,board=("Qc","5s","7c"),hide=("hero.1","hero.2"))
        self.assertFalse(current.hero_cards and set(current.hero_cards).intersection(current.visible_cards or ()))
