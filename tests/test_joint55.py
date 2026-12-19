from itertools import product
import unittest
import numpy as np
from poker_ai_pro.joint55 import deal,equity
from poker_ai_pro.pf_ranges import COMBOS
from poker_ai_pro.g54.poker_math.cards import DECK,reference_rank


def index(pair):
    return next(i for i,h in enumerate(COMBOS) if set(h)==set(pair))


class Joint55(unittest.TestCase):
    def test_physical_deal_and_showdown(self):
        for n in range(2,10):
            w={s:np.ones(1326) for s in range(1,n+1)}
            board=('2h','7d','9s','Ac','Kd')[:(0,3,4,5)[n%4]]
            holes,cards,ranks,d=deal(board,w,120,55,{1:('Qd','Jd')})
            self.assertAlmostEqual(sum(v['share'] for v in equity(ranks).values()),1.)
            self.assertEqual(d['ess'],120)
            for j,row in enumerate(cards):
                shown=tuple(DECK[i] for i in row)
                self.assertEqual(shown[:len(board)],board)
                hands=[COMBOS[x[j]] for x in holes.values()]
                self.assertEqual(set(hands[0]),{'Qd','Jd'})
                self.assertEqual(len(set(shown).union(*hands)),5+2*n)
                if j<5:
                    v=[reference_rank(shown+h) for h in hands]
                    self.assertEqual([r==max(v) for r in v],
                                     [r[j]==max(a[j] for a in ranks.values()) for r in ranks.values()])

    def test_exact_three_seat_conditioning(self):
        options=[['AsAh','KdKs','4h2d'],['AsQs','AcKc','ThTs'],['QsAc','KsTs','Ah4h']]
        board=('2s','5s','7c','Td','Kc')
        w={}
        for seat,row in enumerate(options,1):
            w[seat]=np.zeros(1326)
            for pair,p in zip(row,(9,3,1)):
                w[seat][index((pair[:2],pair[2:]))]=p
        ref=np.zeros(3)
        mass=0
        for idx in product(*(np.flatnonzero(p) for p in w.values())):
            hands=[COMBOS[i] for i in idx]
            if len(set(board).union(*hands))!=11:
                continue
            p=np.prod([x[i] for x,i in zip(w.values(),idx)])
            ranks=[reference_rank(board+h) for h in hands]
            win=np.array([x==max(ranks) for x in ranks])
            ref+=win*p/win.sum()
            mass+=p
        _,_,ranks,d=deal(board,w,30000,101)
        self.assertTrue(d['conditioned_cards'])
        for goal,row in zip(ref/mass,equity(ranks).values()):
            self.assertLess(abs(row['share']-goal),5*row['se']+1e-6)

    def test_concentrated_and_impossible(self):
        w=np.ones(1326)
        w[0]=1e80
        a=deal((),dict.fromkeys(range(1,10),w),500,51)
        self.assertTrue(np.all(sum((x==0).astype(int) for x in a[0].values())==1))
        w[1:]=0
        with self.assertRaises(ValueError):
            deal((),{1:w,2:w},8,51)
        with self.assertRaises(ValueError):
            deal(('As','Qd','2s'),{1:w,2:w},8,51,{1:('As','Kh')})

    def test_shared_board(self):
        d=deal(('As','Ks','Qs','Js','Ts'),{},10,12,{1:('Ac','2h'),9:('Ah','3h')})
        self.assertEqual(equity(d[2])[1],dict(share=.5,se=0.))
