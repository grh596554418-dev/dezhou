from dataclasses import replace
from unittest import TestCase

from poker_ai_pro.observation import Observation, Field
from poker_ai_pro.opening242 import inherit_stack, opening_gap242
from poker_ai_pro.state import TableState


def sample(index, action=None, extra=0):
    bets = (4,2,0,0,0,0,0,4 if action=="call" else 0,4)
    stacks = tuple(500-b+(extra if i==7 else 0) for i,b in enumerate(bets))
    state = TableState(index,"ok",str(index),hand_id="A",dealer=3,street="preflop",
                       seats=(True,)*9,stacks=stacks,contributions=bets,pot=18+sum(bets))
    fields = {"pot.total":state.pot,"pot.collected":18,"hero.card_backs":True,
              "dealer":3,"hand.action_labels":(None,)*7+(action,"call")}
    for seat in range(1,10):
        fields[f"seat.{seat}.bet"] = bets[seat-1]
        fields[f"seat.{seat}.stack"] = stacks[seat-1]
    obs = Observation(str(index),"desktop",index,"table",{k:Field(v,.9) for k,v in fields.items()})
    return index,obs,state


class Opening242(TestCase):
    def test_one_confirmed_flat_action(self):
        epochs = (1,)*10
        gap = (2,Observation("2","desktop",2,"table",{},"layout_mismatch"),None)
        for action in ("call","fold"):
            rows = sample(1),gap,sample(3,action)
            self.assertTrue(opening_gap242(rows,2,epochs,epochs))
            self.assertFalse(opening_gap242(rows,2,epochs,(2,)*10))
            self.assertFalse(opening_gap242((rows[0],gap,sample(3,action,1)),2,epochs,epochs))
            self.assertFalse(opening_gap242((rows[0],gap,sample(3,"check")),2,epochs,epochs))
            other = replace(gap[1],fields={"identity.room_change":Field(True,.9)})
            self.assertFalse(opening_gap242((rows[0],(2,other,None),rows[2]),2,epochs,epochs))

    def test_hero_anchor_requires_continuous_same_wager_and_matching_read(self):
        _,_,previous = sample(1)
        _,obs,state = sample(2,"call")
        current = replace(state,stacks=(None,*state.stacks[1:]))
        obs.fields["seat.1.stack"] = Field(reason="stack_plate_unconfirmed")
        self.assertIs(inherit_stack(previous,current,obs),current)
        obs.fields["seat.1.stack_supplement"] = Field(496,.9)
        restored = inherit_stack(previous,current,obs)
        self.assertEqual(restored.stacks,state.stacks)
        self.assertEqual(dict(restored.sources219)["seat.1.stack"],"1")
        for change in (dict(stacks=None),dict(pot=None),dict(seats=None),dict(contributions=None),
                       dict(hand_id="B"),dict(street="flop"),dict(contributions=(6,)*9)):
            modified = replace(current,**change)
            self.assertIs(inherit_stack(previous,modified,obs),modified)
            self.assertIs(inherit_stack(replace(previous,**change),current,obs),current)
        obs.fields["seat.1.stack_supplement"] = Field(495,.9)
        self.assertIs(inherit_stack(previous,current,obs),current)
