from unittest import TestCase

from poker_ai_pro.money137 import crosscheck, waiting244
from poker_ai_pro.observation import Field, Observation
from poker_ai_pro.state import TableState


def opening(unit):
    obs = Observation("start","desktop",1,"table",{
        "dealer": Field(3,.9),
        "hand.action_labels": Field((None,)*9,.9),
        "seat.5.not_dealt": Field(True,.9,reason="buy_in_or_approval_overlay_zero_stack")})
    return dict(obs=obs,dealer=3,ante=unit,seats=(True,)*9,bets=(2*unit,unit)+(0,)*7,
                stacks=(500,)*4+(0,)+(500,)*4,pot=unit*11,collected=unit*8)


class WaitingSeat244(TestCase):
    def test_only_the_confirmed_waiting_balance_may_change(self):
        for unit in (2,3):
            opening_row = opening(unit)
            waiting = waiting244(**opening_row)
            self.assertEqual(waiting,5)
            prior = TableState(1,"ok",hand_id="H",street="preflop",seats=opening_row["seats"],
                               contributions=opening_row["bets"],stacks=opening_row["stacks"])
            args = prior,"H","preflop",prior.seats
            funded = (500,)*9
            self.assertTrue(crosscheck(*args,prior.contributions,funded))
            self.assertIsNone(crosscheck(*args,prior.contributions,funded,waiting=waiting))
            self.assertTrue(crosscheck(*args,prior.contributions,(*funded[:-1],400),waiting=waiting))
            paid = (*prior.contributions[:4],2*unit,0,0,0,0)
            self.assertTrue(crosscheck(*args,paid,funded,waiting=waiting))

    def test_zero_alone_or_an_action_is_not_a_waiting_seat(self):
        for unit in (2,3):
            row = opening(unit)
            for change in (dict(collected=unit*9,pot=unit*12),dict(stacks=(500,)*9),
                           dict(bets=(unit,2*unit)+(0,)*7),dict(stacks=(0,)*9)):
                self.assertIsNone(waiting244(**{**row,**change}))
            fields = row["obs"].fields
            for action in ("fold","all_in","call"):
                fields["hand.action_labels"] = Field((None,)*4+(action,)+(None,)*4,.9)
                self.assertIsNone(waiting244(**row))
            fields["hand.action_labels"] = Field((None,)*9,.9)
            fields["hand.all_in"] = Field(True,.9)
            self.assertIsNone(waiting244(**row))
            del fields["hand.all_in"],fields["seat.5.not_dealt"]
            self.assertIsNone(waiting244(**row))
