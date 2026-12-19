from dataclasses import replace
from unittest import TestCase

from poker_ai_pro.g54.poker_math.cards import DECK
from poker_ai_pro.hand112 import play
from poker_ai_pro.table111 import SEATS, deal


def passive(v):
    return ("CALL" if v.due else "CHECK",v.call)


class Hand(TestCase):
    def test_visibility_rotation_and_blinds(self):
        for bb in (4,6):
            d=deal(9,bb=bb)
            def bot(v):
                self.assertEqual(v.hand,d.holes[v.seat-1])
                self.assertFalse(hasattr(v,"holes") or hasattr(v,"seed"))
                self.assertEqual(v.board,d.view(v.seat,v.street).board)
                self.assertEqual(v.committed[v.seat-1]+v.stack,v.ceiling)
                return passive(v)
            result=play(d,bot)
            self.assertEqual(len(result.events),36)
            self.assertEqual([e.seat for e in result.events[::9]],[7,9,9,9])
            self.assertEqual(result.events[8].kind,"CHECK")
            self.assertEqual(sum(result.paid.values()),9*(bb+bb//2))
            self.assertEqual(result.rake,sum(result.paid.values())*3//100)
            self.assertEqual(sum(result.net.values()),-result.rake)

    def test_walk_and_no_flop_fee(self):
        result=play(deal(1),lambda v: ("FOLD",0))
        self.assertEqual((result.main_winners,result.rake,result.board),((8,),0,()))
        self.assertEqual(result.refunds[8],3)
        self.assertEqual(result.net[8],27)
        self.assertEqual(len(result.events),8)

    def test_stack_layers_and_refund(self):
        stacks={s:s*100 for s in SEATS}
        result=play(deal(1),lambda v: ("ALL_IN",v.ceiling) if v.minimum else passive(v),stacks=stacks)
        self.assertEqual(result.refunds[9],100)
        self.assertEqual(result.rake,18)
        self.assertEqual(len(result.pots),8)
        for i,p in enumerate(result.pots):
            self.assertEqual(p.gross,(9-i)*100)
            self.assertEqual(p.eligible,tuple(range(i+1,10)))
            self.assertEqual(sum(n for _,n in p.payouts)+p.rake,p.gross)
        self.assertEqual(sum(result.net.values()),-18)
        self.assertEqual(len(result.board),5)

    def test_short_jams_reopen_only_cumulatively(self):
        def hand(second):
            stacks=dict.fromkeys(SEATS,100)
            stacks.update({6:18,5:second+3})
            seen=[]
            def bot(v):
                if v.street=="preflop":
                    if v.seat==7:
                        if not v.history:
                            return "RAISE",12
                        seen.append(v.minimum)
                    if v.seat in (5,6):
                        return "ALL_IN",v.ceiling
                return passive(v)
            play(deal(11),bot,stacks=stacks)
            return seen
        self.assertEqual(hand(17),[None])
        self.assertEqual(hand(18),[24])

    def test_last_funded_cannot_raise_against_allins(self):
        stacks=dict.fromkeys(SEATS,3)
        stacks.update({7:100,8:9,9:6})
        result=play(deal(22),passive,stacks=stacks)
        self.assertEqual([e.seat for e in result.events],[7])
        self.assertEqual(result.events[-1].minimum,None)
        self.assertEqual(len(result.board),5)

    def test_odd_chip_after_button(self):
        royal=("Tc","Jc","Qc","Kc","Ac")
        deck=[c for c in DECK if c not in royal]
        fixed=replace(deal(11),holes=tuple(tuple(deck[i:i+2]) for i in range(0,18,2)),board=royal)
        result=play(fixed,passive)
        self.assertEqual(result.main_winners,SEATS)
        self.assertEqual(result.rake,2)
        self.assertEqual([result.payouts[s] for s in (9,8,7,6,5,4,3,2,1)],[9]*7+[8]*2)

    def test_reject_bad_moves_and_unfunded_blinds(self):
        for action in [("RAISE",11),("CHECK",0),("CALL",True),("ALL_IN",20),("BET",20),("FOLD",6)]:
            with self.assertRaises(ValueError):
                play(deal(0),lambda v:action)
        with self.assertRaises(ValueError):
            play(deal(0),passive,stacks=dict.fromkeys(SEATS,8))
