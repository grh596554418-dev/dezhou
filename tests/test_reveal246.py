from dataclasses import replace
from unittest import TestCase
from poker_ai_pro.observation import Field
from poker_ai_pro.offline_review.ranges import RouteAction
from poker_ai_pro.reveal246 import completed, closing_check
from poker_ai_pro.state import HandContext
from tests.test_reveal208 import sample


def flop():
    prev,_=sample(1)
    now,s=sample(2)
    for obs in (prev,now):
        obs.fields["hand.settlement_banner"]=Field(False,1)
    prev.fields["board.2"]=prev.fields["board.3"]=Field(False,.9)
    now.fields["hero.to_act"]=Field(True,.85)
    now.fields["board.verified246"]=Field(s.visible_cards,.9,reason="independent_rank_suit246")
    return prev,now,HandContext((None,"H5"),2,(),"h",s.hero_cards),s.visible_cards,2_000_000_000


class Reveal246(TestCase):
    def test_flop_requires_direct_prefix_and_independent_confirmation(self):
        self.assertTrue(completed(*flop()))
        for i,key,value in ((0,"board.1","Ad"),(0,"seat.1.stack",1211),(0,"pot.total",70),
                            (1,"hero.to_act",False),(1,"board.verified246",None),(1,"hero.1","5s"),
                            (1,"seat.4.bet",2),(1,"board.3","3s"),(1,"hand.side_pot",True)):
            args=flop()
            args[i].fields[key]=Field(value,.95)
            self.assertFalse(completed(*args),key)
        prev,now,*rest=flop()
        self.assertFalse(completed(prev,replace(now,capture_ns=prev.capture_ns),*rest))
        self.assertFalse(completed(prev,replace(now,calibration_id="other"),*rest))

    def test_river_only_after_known_turn_and_animation(self):
        prev,now,context,board,ttl=flop()
        board+=("4h","3d")
        context=replace(context,board=board[:4])
        for i,card in enumerate(board,1):
            prev.fields[f"board.{i}"]=now.fields[f"board.{i}"]=Field(card,.9)
        now.fields["board.verified246"]=Field(board,.9,reason="independent_rank_suit246")
        now.fields["hero.to_act"]=Field(False,.85)
        prev.fields["board.5"]=Field(reason="covered_or_animating")
        self.assertTrue(completed(prev,now,context,board,ttl))
        prev.fields["board.5"]=Field(reason="conflict")
        self.assertFalse(completed(prev,now,context,board,ttl))

    def test_no_inferred_turn_check_facing_money_or_when_not_last(self):
        row=dict(frame=1,hero246=True,pot=198,collected=198,contributions=(0,)*9,
                 action_labels=(None,)*3+("check","check")+(None,)*4,stack_candidates=(500,)*9)
        last=dict(row,frame=2,hero246=None)
        river=dict(last,frame=4,street="river",verified246=True)
        checks=[RouteAction("turn",s,"check") for s in (5,4)]
        def test(old=row,new=river,active=(1,4,5),actions=checks):
            return closing_check([old,last],new,active,(0,)*9,actions,6)
        self.assertEqual(test().seat,1)
        self.assertIsNone(test(active=(1,4,5,8)))
        self.assertIsNone(test(actions=checks[:1]))
        for change in (dict(pot=201),dict(hero246=False),dict(all_in220=(4,)),
                       dict(contributions=(0,)*4+(3,)+(0,)*4),dict(stack_candidates=(499,)*9)):
            self.assertIsNone(test(old=dict(row,**change)))
