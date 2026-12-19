import unittest
import numpy as np

from poker_ai_pro.pf_cal52 import scores,calibration
from poker_ai_pro.pf_ranges import CLASSES,COMBOS,DEPTHS,hand_class
from poker_ai_pro.generate_pf_cal52 import solve


class Calibration(unittest.TestCase):
    def test_top_anchor(self):
        aces=np.array([hand_class(c)=='AA' for c in COMBOS])
        for depth in (*DEPTHS,5,55,900):
            for pos in ('UTG','UTG+1','UTG+2','LJ','HJ','CO','BTN','SB','BB','BTN / SB'):
                _,s=scores(depth,pos,[('raise',3)])
                self.assertGreater(s[aces].min(),.992)
                self.assertGreater(s[aces].min(),s[~aces].max())

    def test_analytic(self):
        # Point mass with 50% showdown equity. SB jams, BB calls. EV +1 over folding.
        a=solve(np.array([[.5]]),np.array([[1.]]),100)
        self.assertGreater(a['jam'][0],.999)
        self.assertGreater(a['call'][0],.999)
        self.assertLess(a['gap_bb'],.00001)

    def test_generated(self):
        data=calibration()
        self.assertLess(data['max_random_diff'],.025)
        eq=dict(zip(CLASSES,data['random']))
        self.assertTrue(.83<eq['AA']<.87)
        self.assertTrue(.31<eq['72o']<.36)
        self.assertAlmostEqual(sum(eq[hand_class(c)] for c in COMBOS)/1326,.5,delta=.003)
        for d in DEPTHS:
            game=data['strategies'][str(d)]
            self.assertLess(game['gap_bb'],.0001)
            for key in ('jam','call'):
                self.assertEqual(len(game[key]),169)
                self.assertTrue(all(0<=v<=1 for v in game[key]))

    def test_transfer(self):
        aa=COMBOS.index(('Ac','Ad'))
        weak=COMBOS.index(('2c','7d'))
        for depth in (5,20,55,100,220,400,900):
            empty,score=scores(depth,'UTG',[])
            self.assertEqual(len(score),1326)
            self.assertTrue(np.all(empty==1))
            self.assertTrue(np.all((score>0)&(score<=1)))
            jam,_=scores(depth,'UTG',[('allin',depth)])
            self.assertGreater(jam[aa],jam[weak])
            call,_=scores(depth,'BB',[('call',depth)])
            self.assertGreater(call[aa],call[weak])
            self.assertTrue(np.all(call>0))
        self.assertFalse(np.array_equal(scores(100,'UTG',[])[1],scores(100,'BTN',[])[1]))
        with self.assertRaises(ValueError):
            scores(0,'BB',[])
