"""Only players already out of action at the left boundary are exempt."""
from dataclasses import replace
from unittest import TestCase

from poker_ai_pro.live_g54 import LivePrefix
from poker_ai_pro.observation import Field
from poker_ai_pro.quarantine209 import MONEY_GAP
from tests.test_reveal208 import sample


def mixed(i, *, reveal, late=False, late_allin=False, change=None, pause=False):
    # Eight dealt, one folded and one called all-in. No side pot yet.
    o,s=sample(i if reveal else 0)
    collected=reveal and i>0
    total=66 if reveal or i!=1 else 68
    bets=(0,)*9 if collected else (6,6,0,0,6,6,6,6,6)
    stacks=(1210,1210,None,None,0,1210,1210,1210,1210)
    occupied=(True,True,True,False,True,True,True,True,True)
    labels=(None,None,"fold")+(None,)*6
    values={"pot.total":total,"pot.collected":66 if collected else 24,"hand.action_labels":labels}
    for seat in range(1,10):
        values[f"seat.{seat}.occupied"]=occupied[seat-1]
        values[f"seat.{seat}.stack"]=stacks[seat-1]
        values[f"seat.{seat}.bet"]=bets[seat-1]
    if i==1:
        if change:
            values.update(change)
    fields={**o.fields,**{key:Field(value,.99) for key,value in values.items()}}
    stamp=i*(700_000_000 if reveal else 250_000_000)
    if pause and i:
        stamp+=2_000_000_000
    obs=replace(o,frame_id=str(i),fields=fields,capture_ns=stamp)
    state=replace(s,evidence=str(i),revision=i,pot=total,seats=occupied,stacks=stacks,
                  contributions=bets,folded217=() if i==0 and late else (3,),
                  all_in220=() if i==0 and late_allin else (5,))
    if not reveal and i==1:
        state=replace(state,status="amount_unconfirmed")
    return obs,state


def chain(reveal,**opts):
    prefix=LivePrefix()
    for i in range(4 if reveal else 3):
        obs,state=mixed(i,reveal=reveal,**opts)
        prefix.capture(i,obs,state)
        if i==1 and not reveal:
            prefix.mark_gap(MONEY_GAP)
    return prefix,state


class Boundaries220(TestCase):
    def test_full_collection_preserves_real_inputs_and_does_not_invent_a_call(self):
        prefix,state=chain(True)
        self.assertIsNone(prefix.blocked_reason)
        self.assertTrue(prefix.timeline207.events[0]["recovered"])
        self.assertEqual([r["frame"] for r in prefix.rows],[0,3])
        self.assertEqual(sum(prefix.rows[0]["contributions"]),42)
        self.assertEqual(prefix.rows[1]["collected"],66)
        # Missing opening history cannot be reconstructed just from a
        # balanced collection. The final route gate still has work to do.
        route=prefix.actions(state,dict.fromkeys([1,2,3,5,6,7,8,9],"seat"))
        self.assertIn("unknown",[a.kind for a in route])

    def test_single_bad_pot_does_not_enter_followup_rows(self):
        prefix,_=chain(False)
        self.assertIsNone(prefix.blocked_reason)
        self.assertEqual(prefix.excluded209,[1])
        self.assertEqual([r["pot"] for r in prefix.rows],[66,66])
        self.assertEqual(prefix.samples209[1][1].fields["pot.total"].value,68)

    def test_intermediate_irrelevant_balances_can_disappear(self):
        for reveal in (True,False):
            with self.subTest(reveal=reveal):
                prefix,_=chain(reveal,change={"seat.3.stack":855,"seat.5.stack":None})
                self.assertIsNone(prefix.blocked_reason)

    def test_unsafe_gap_never_recovers(self):
        cases=[dict(pause=True),dict(late=True),dict(late_allin=True)]
        cases.extend(dict(change=change) for change in [
            {"seat.1.stack":1209},{"seat.6.stack":None},{"seat.5.stack":1},
            {"seat.4.occupied":True},{"seat.4.bet":9},{"seat.5.bet":12},
            {"seat.1.occupied":False},{"hand.external_transfers":True},
            {"hand.action_labels":(None,None,"fold",None,None,"raise",None,None,None)},
            {"hand.side_pot":True},{"hand.settlement_banner":True},{"identity.room_change":True},
            {"dealer":7},{"hero.2":"Qd"}])
        for reveal in (True,False):
            for opts in cases:
                with self.subTest(reveal=reveal,opts=opts):
                    prefix,_=chain(reveal,**opts)
                    self.assertTrue(prefix.blocked_reason)
                    self.assertFalse(prefix.excluded209)
                    if reveal:
                        self.assertFalse(prefix.timeline207.events[0]["recovered"])
