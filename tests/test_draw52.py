import random
import unittest
import numpy as np
from poker_ai_pro.pf_draw52 import rank7,sample
from poker_ai_pro.pf_ranges import COMBOS
from poker_ai_pro.g54.poker_math.cards import DECK,reference_rank
from poker_ai_pro.g54.poker_math.hand_masks import mask_rank


class Draw52(unittest.TestCase):
    def test_ranking(self):
        rng = random.Random(52)
        deals = [rng.sample(DECK,7) for _ in range(5000)]
        deals.extend(s.split() for s in (
            'As 2s 3s 4s 5s Ts Kh','Ah Ad Ac As 2s 5s 4c',
            'Ah Ad Ac 2h 2s 2c 3c','As Kh Qd Jh Td 5s 4s',
            'Ad Kd Qh Jd Th 2s 3s','Ks Qs Js Ts As 8s 9s'))
        values = rank7([[DECK.index(c) for c in row] for row in deals])
        ordered = sorted((reference_rank(row) if i>=4900 else mask_rank(row),v)
                         for i,(row,v) in enumerate(zip(deals,values)))
        for (a,x),(b,y) in zip(ordered,ordered[1:]):
            self.assertEqual(a==b,x==y)
            self.assertLessEqual(x,y)

    def test_joint_distribution(self):
        # Three legal combinations with relative probabilities 1,2,6.
        a,b,c,d = [COMBOS.index(tuple(pair.split())) for pair in
                   ('2c 2d','3c 3d','3c 4s','5c 5d')]
        weights = np.zeros((2,1326))
        weights[0,[a,b]] = [1,3]
        weights[1,[c,d]] = [1,2]
        deals,ranks = sample(np.random.default_rng(47),('Ah','Ad'),weights,18000)
        self.assertEqual(ranks.shape,(18000,3))
        for u,v,p in ((a,c,1),(a,d,2),(b,d,6),(b,c,0)):
            count = np.sum((deals[:,0]==u)&(deals[:,1]==v))
            self.assertLessEqual(abs(count-2000*p),200 if p else 0)

    def test_many_seats(self):
        w = np.ones((8,1326))
        w[2,100:] = 0
        rows,ranks = sample(np.random.default_rng(3),('As','Kh'),w,2000)
        self.assertEqual(ranks.shape,(2000,9))
        for row in rows:
            self.assertEqual(len({c for i in row for c in COMBOS[i]}|{'As','Kh'}),18)
        with self.assertRaises(ValueError):
            rank7([[0,1,2,3,4,5,5]])
        with self.assertRaises(ValueError):
            sample(np.random.default_rng(3),('As','Kh'),[np.zeros(1326)],3)
