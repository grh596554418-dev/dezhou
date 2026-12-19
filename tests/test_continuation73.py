from unittest import TestCase
from unittest.mock import patch
from poker_ai_pro.continuation73 import continue_streets,postflop_plan
from poker_ai_pro.g54.poker_math.cards import DECK
from poker_ai_pro.g54.poker_math.settlement import layer_pots
from poker_ai_pro.g54_offline_tree import betting_round
from poker_ai_pro.future72 import continue_streets as v72


def options(n=3):
    ring=list(range(1,n+1))
    return dict(active=set(ring),final=dict.fromkeys(ring,10),
                order=ring[1:]+[1],capacity=dict.fromkeys(ring,250),positions={},
                board=DECK[:5],shown=0,holes={s:DECK[5+s*2:7+s*2] for s in ring},
                ante=3*n,bb=6,rolls={k:[.99]*36 for k in (3,4,5)},play=betting_round)


class Continuation(TestCase):
    def test_reveal_prefix_and_order(self):
        x=options()
        seen=[]
        def chk(board,hand,*args):
            seen.append((tuple(board),tuple(hand),args[-2]))
            return 'CHECK',0
        x['rolls']={k:[k/10+i/100 for i in range(3)] for k in (3,4,5)}
        with patch('poker_ai_pro.continuation73.choose',chk),patch('poker_ai_pro.future72.choose',chk):
            a=continue_streets(**x)
            self.assertEqual(a,continue_streets(**x))
        self.assertEqual(seen,[(tuple(x['board'][:k]),tuple(x['holes'][s]),x['rolls'][k][j])
                          for k in (3,4,5) for j,s in enumerate((2,3,1))]*2)
        self.assertEqual(a[1],x['final'])

    def test_short_stacks_and_refunds(self):
        x=options()
        x['capacity']={1:10,2:200,3:40}
        with patch('poker_ai_pro.continuation73.choose',side_effect=[('BET',60),('CALL',30)]) as action:
            live,amounts,trace,_,refund=continue_streets(**x)
        self.assertEqual(action.call_args_list[1].args[10],69)
        self.assertEqual(refund,30)
        self.assertEqual(amounts,{1:10,2:40,3:40})
        self.assertEqual([k for k,_ in trace],[3])
        self.assertEqual([p.gross for p in layer_pots(dict.fromkeys(live,3),amounts,live,merge=True)],[39,60])

    def test_counts_and_legacy(self):
        for n in range(2,10):
            x=options(n)
            self.assertEqual([k for k,_ in continue_streets(**x)[2]],[3,4,5])
            for k in (3,4,5):
                x['shown']=k
                self.assertEqual(continue_streets(**x),v72(**x))
            x['shown']=0
            x['capacity']=x['final'].copy()
            x['rolls']={}
            self.assertEqual(continue_streets(**x)[2],[])

    def test_no_invest_and_invalid_accounting(self):
        x=options(2)
        with patch('poker_ai_pro.continuation73.choose',return_value=('BET',36)):
            live,final,_,_,refund=continue_streets(**x,no_invest=1)
            self.assertEqual((live,final,refund),({2},x['final'],36))
        x['play']=lambda *a,**kw:({1,2},{1:11,2:10},[],0,0)
        with self.assertRaises(ArithmeticError):
            continue_streets(**x)

    def test_sizing_legal_and_contextual(self):
        def plan(board=('As','7d','2c'),**kw):
            return postflop_plan(board,**dict(dict(pot=100,high=0,due=0,effective=600,
                                active=2,position='BTN',lo=6,hi=550),**kw))
        dry=plan()
        for variant in (plan(('As','Ks','Qc')),plan(position='BB'),plan(active=4),plan(effective=40)):
            self.assertNotEqual(dry['targets'],variant['targets'])
        self.assertAlmostEqual((1+2*dry['geometric'])**3,13.)
        for n in range(2,10):
            q=plan(high=30,due=20,lo=60,hi=180,step=7,active=n)
            self.assertTrue(1<=len(q['targets'])<=3)
            self.assertTrue(all(60<=t<=180 and (t-60)%7==0 for t in q['targets']))
        self.assertEqual(plan(lo=4,hi=4)['targets'],[4])
        with self.assertRaises(ValueError):plan(step=0)
        with self.assertRaises(ValueError):plan(('As','As','7d'))
