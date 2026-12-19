"""Continuity is recoverable only across a uniquely observed full collection."""
from dataclasses import replace
from unittest import TestCase

from poker_ai_pro.observation import Field, Observation
from poker_ai_pro.live_g54 import LivePrefix
from poker_ai_pro.state import TableState


def sample(i):
    left = i == 0
    hero, board = ("6s","Tc"), ("6h","Qh","6c")
    stack, labels = (1210,)*9, (None,)*9
    bets = (6,)*9 if left else (0,)*9
    values = {"surface":"table","dealer":2,"hero.1":hero[0],"hero.2":hero[1],
              "hand.action_labels":labels,"pot.total":81,"pot.collected":27 if left else 81}
    for j in range(9):
        values[f"seat.{j+1}.bet"] = bets[j]
        values[f"seat.{j+1}.stack"] = stack[j]
    for j in range(5):
        values[f"board.{j+1}"] = False if left or j>=3 else (None if i==1 and j>0 else board[j])
    obs = Observation(str(i),"desktop",i*700_000_000,"H5",
                      {k:Field(v,.93) for k,v in values.items()})
    bound = i in (0,3)
    state = TableState(i,"ok" if bound else "board_in_transition",evidence=str(i),
                       hand_id="a" if bound else None, dealer=2, hero_cards=hero,
                       street=("preflop" if left else "flop") if bound else None,
                       visible_cards=() if left else board, stacks=stack,
                       contributions=bets,pot=81,seats=(True,)*9)
    return obs,state


def run(*, change=None, delayed=False, blocked=False):
    p = LivePrefix()
    for i in range(4):
        obs,state = sample(i)
        if i==1 and change:
            name,value = change
            obs = replace(obs,fields={**obs.fields,name:Field(value,.93)})
        if delayed and i>0:
            obs = replace(obs,capture_ns=obs.capture_ns+2_000_000_000)
        if blocked and i==1:
            p.mark_gap("worker stopped")
        p.capture(i,obs,state)
    return p


class Reveal208(TestCase):
    def test_no_action_synthesized_and_cards_reveal_in_order(self):
        prefix = run()
        self.assertIsNone(prefix.blocked_reason)
        self.assertTrue(prefix.timeline207.events[0]["recovered"])
        self.assertEqual([r["frame"] for r in prefix.rows],[0,3])

    def test_missing_pot_movement_new_actions_side_pots_and_boundary(self):
        for change in (("pot.total",None),("pot.collected",30),("seat.1.bet",1),
                       ("seat.4.stack",0),("seat.2.stack",1209),("board.3","Js"),
                       ("hand.side_pot",True),("hand.action_labels",("fold",)+(None,)*8),
                       ("hero.to_act",True),("table_id","B"),("dealer",3),("hero.1","As")):
            with self.subTest(change=change):
                p = run(change=change)
                self.assertTrue(p.blocked_reason)
                self.assertFalse(p.timeline207.events[0]["recovered"])

    def test_same_uninterrupted_hero_turn_binds_only_on_complete_board(self):
        for held in (False,True):
            prefix = LivePrefix()
            for i in range(4):
                obs,state = sample(i)
                if i in (2,3):
                    obs = replace(obs,fields={**obs.fields,"hero.to_act":Field(True,.95)})
                if i == 2:
                    state = replace(state,status="awaiting_confirmation")
                elif i == 3:
                    state = replace(state,hero_to_act=held)
                prefix.capture(i,obs,state)
            self.assertEqual(prefix.timeline207.events[0]["recovered"],held)

    def test_real_gap_and_existing_block_never_clear(self):
        self.assertTrue(run(delayed=True).blocked_reason)
        self.assertEqual(run(blocked=True).blocked_reason,"worker stopped")
