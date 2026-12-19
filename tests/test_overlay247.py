from dataclasses import replace
from unittest import TestCase

from poker_ai_pro.live_g54 import LivePrefix
from poker_ai_pro.observation import Field, Observation
from poker_ai_pro.state import TableState


def run(*,change=None,epoch=False,jump=False):
    prefix=LivePrefix()
    bets=(0,0,57,6,3,0,0,0,0)
    labels=(None,"fold","raise")+(None,)*6
    owners=("absent","present","present")+("absent",)*6
    for frame in range(8):
        hidden=2<=frame<7
        values={"dealer":6,"layout":"h5-831",**{f"board.{i}":False for i in range(1,6)}}
        turn=frame>0
        status="table_layout_unconfirmed" if hidden else "ok"
        id_=f"desktop:{frame}"
        if hidden:
            st=TableState(frame,status,evidence=id_)
        else:
            wagers=bets if turn else (0,0,0,6,3,0,0,0,0)
            stacks=(2000,2000,1943 if turn else 2000)+(2000,)*6
            values.update({"surface":"table","hero.to_act":turn,"hand.action_labels":labels if turn else (None,)*9,
                           "hand.settlement_banner":False,"pot.total":27+sum(wagers),"pot.collected":27,
                           "squid.remaining":6})
            for i in range(9):
                values.update({f"seat.{i+1}.stack":stacks[i],f"seat.{i+1}.bet":wagers[i],
                               f"seat.{i+1}.occupied":True,f"squid.seat.{i+1}":owners[i]})
            st=TableState(frame,status,evidence=id_,hand_id="h",street="preflop",dealer=6,
                          visible_cards=(),hero_cards=("6d","8d"),seats=(True,)*9,stacks=stacks,
                          pot=27+sum(wagers),contributions=wagers,hero_to_act=turn,squid_remaining=6,
                          squid_owners=owners,folded217=(2,) if turn else ())
        fields={k:Field(v,.9) for k,v in values.items()}
        for i,c in enumerate(("6d","8d"),1):
            fields[f"hero.{i}"]=Field(c,.72,reason="dim_face_rank_and_suit") if hidden else Field(c,.9)
        if change and change[0]==frame:
            fields[change[1]]=Field(change[2],.9)
        o=Observation(id_,"desktop",frame*450_000_000+(2_000_000_000 if jump and frame>=5 else 0),
                      "h5:unconfirmed" if hidden else "h5:compact",fields,status=status)
        prefix.capture(frame,o,st,generations=(2 if epoch and frame==7 else 1,)*10)
    return prefix,st


class Overlay247(TestCase):
    def test_same_action_restored_not_repeated(self):
        prefix,state=run()
        self.assertFalse(prefix.blocked_reason)
        actions=prefix.actions(state,range(1,10))
        self.assertEqual([a.seat for a in actions],[3,2])
        self.assertEqual(actions.resume247["source_frame"],"desktop:1")
        self.assertEqual(actions.resume247["frame"],"desktop:7")
        self.assertEqual([r["frame"] for r in prefix.rows],[0,1,7])

    def test_changed_or_ambiguous_evidence_rejected(self):
        for change in ((3,"seat.3.bet",1),(4,"hero.2",None),(5,"dealer",7),(3,"squid.seat.2","absent"),
                       (3,"hero.to_act",False),(5,"board.1","As"),(7,"pot.total",96),(7,"seat.3.stack",1942),
                       (7,"squid.remaining",5),(7,"hero.1","6s"),(7,"seat.4.occupied",False),
                       (7,"hand.action_labels",None),(7,"hero.to_act",None),(3,"identity.room_change",True)):
            self.assertTrue(run(change=change)[0].blocked_reason,change)
        self.assertTrue(run(epoch=True)[0].blocked_reason)
        self.assertTrue(run(jump=True)[0].blocked_reason)
