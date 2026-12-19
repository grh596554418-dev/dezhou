from unittest import TestCase
from unittest.mock import patch
from poker_ai_pro.future72 import continue_streets,_safe_showdown
from poker_ai_pro.g54_offline_tree import betting_round
from poker_ai_pro.g54.poker_math.cards import DECK
from poker_ai_pro.g54.poker_math.settlement import layer_pots


def options(n=3):
    seats=range(1,n+1)
    return dict(active=set(seats),final=dict.fromkeys(seats,10),order=[*range(2,n+1),1],
        capacity=dict.fromkeys(seats,200),positions={},board=DECK[:5],shown=3,
        holes={s:DECK[5+s*2:7+s*2] for s in seats},ante=3*n,bb=6,
        rolls={4:[.999]*36,5:[.999]*36},play=betting_round)


class Future(TestCase):
    def test_prefix_order_and_stream_reset(self):
        x=options()
        calls=[]
        def chk(board,hand,*args):
            calls.append((tuple(board),tuple(hand),args[-2]))
            return 'CHECK',0
        x['rolls'][4]=[.1,.2,.3]
        x['rolls'][5]=[.4,.5,.6]
        with patch('poker_ai_pro.future72.choose',chk):
            a=continue_streets(**x)
            b=continue_streets(**x)
        self.assertEqual(a,b)
        self.assertEqual(calls[:6],calls[6:])
        self.assertEqual(calls[:6],[(tuple(x['board'][:k]),tuple(x['holes'][s]),x['rolls'][k][j])
            for k in (4,5) for j,s in enumerate((2,3,1))])

    def test_short_allin_and_refund(self):
        x=options()
        x['capacity']={1:10,2:200,3:40}
        with patch('poker_ai_pro.future72.choose',side_effect=[('BET',60),('CALL',30)]) as action:
            live,amounts,trace,_,refund=continue_streets(**x)
        self.assertEqual(action.call_args_list[1].args[10],69)
        self.assertEqual(refund,30)
        self.assertEqual(amounts,{1:10,2:40,3:40})
        self.assertEqual(len(trace),1)
        pots=layer_pots(dict.fromkeys(live,3),amounts,live,merge=True)
        self.assertEqual([p.gross for p in pots],[39,60])
        self.assertEqual(set(pots[1].eligible),{2,3})
        self.assertEqual(x['final'],{1:10,2:10,3:10})

    def test_live_rosters(self):
        for n in range(2,10):
            x=options(n)
            a=continue_streets(**x)
            self.assertEqual([k for k,_ in a[2]],[4,5])
            x['capacity']=x['final']
            self.assertFalse(continue_streets(**x)[2])

    def test_reject_bad_balance(self):
        x=options()
        x['play']=lambda *a,**kw:({1,2,3},{1:10,2:11,3:10},[],0,0)
        with self.assertRaises(ArithmeticError):
            continue_streets(**x)

    def test_private_and_shared_nuts(self):
        self.assertEqual(_safe_showdown(('Tc','Jc','Qc','Kc','Ac'),('2d','3s')),0)
        self.assertEqual(_safe_showdown(('Tc','Jc','Qc','2h','2d'),('Kc','Ac')),1)
        self.assertEqual(_safe_showdown(('Tc','Jc','Qc','2h','2d'),('Ks','As')),-1)

