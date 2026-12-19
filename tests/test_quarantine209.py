from dataclasses import replace
from unittest import TestCase
from poker_ai_pro.live_g54 import LivePrefix
from poker_ai_pro.observation import Field
from poker_ai_pro.quarantine209 import MONEY_GAP
from poker_ai_pro.offline_review.ranges import RouteAction
from tests.test_reveal208 import sample


def sequence(*, perturb=None, hard=False, repeated=False, time_gap=False):
    p = LivePrefix()
    obs,state = sample(0)
    for i in range(3):
        fields = obs.fields.copy()
        st = replace(state,evidence=str(i))
        if i == 1 or (i == 2 and repeated):
            fields["pot.total"] = Field(88,.9)
            st = replace(st,pot=88,status="amount_unconfirmed")
        if i == 1 and perturb:
            fields[perturb[0]] = Field(perturb[1],.95)
        stamp = i*200_000_000 + (2_000_000_000 if i==2 and time_gap else 0)
        p.capture(i,replace(obs,frame_id=str(i),capture_ns=stamp,fields=fields),st)
        if i == 1:
            p.mark_gap(MONEY_GAP)
            if hard:
                p.mark_gap("actual camera pause")
    return p


class Quarantine209(TestCase):
    def test_one_impossible_read_never_used_as_an_action_or_stack(self):
        p = sequence()
        self.assertEqual(p.excluded209,[1])
        self.assertIsNone(p.blocked_reason)
        self.assertEqual([row["frame"] for row in p.rows],[0,2])
        self.assertEqual(p.samples209[1][1].fields["pot.total"].value,88)

    def test_repeat_physical_break_or_conflicting_chips_never_reopen(self):
        for overrides in [dict(repeated=True),dict(hard=True),dict(time_gap=True),
                          dict(perturb=("seat.1.bet",13)),dict(perturb=("seat.4.stack",1209)),
                          dict(perturb=("hand.side_pot",True)),dict(perturb=("seat.2.stack",0)),
                          dict(perturb=("hand.action_labels",("fold",)+(None,)*8))]:
            with self.subTest(overrides=overrides):
                p = sequence(**overrides)
                self.assertTrue(p.blocked_reason)
                self.assertFalse(p.excluded209)

    def test_two_non_independent_stacks_never_fill_an_unreadable_seat(self):
        p = LivePrefix()
        obs,state = sample(0)
        for i in range(3):
            fields = obs.fields.copy()
            fields.pop("seat.3.stack")
            p.capture(i,replace(obs,fields=fields,frame_id=str(i),capture_ns=i*100_000_000),
                      replace(state,evidence=str(i)))
        hidden = replace(state,stacks=(1210,1210,None)+(1210,)*6)
        self.assertNotIn(3,p.stack_evidence(hidden,()))
        fold = RouteAction("preflop",3,"fold",evidence="2:2:action_text")
        self.assertNotIn(3,p.folded_stack_evidence(hidden,(fold,)))
