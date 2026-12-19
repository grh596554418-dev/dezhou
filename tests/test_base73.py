from unittest import TestCase
from unittest.mock import patch
from poker_ai_pro.base73 import run,transfer,adjust,ODDS
from poker_ai_pro.g54.poker_math.squid_round import SquidRound
from poker_ai_pro.squid57 import forecast
from poker_ai_pro.offline_review.unified69 import estimate
from poker_ai_pro.offline_review.training_capture import display
from accept64 import cases
from coverage73 import classic,small
from accept73 import check

class Baseline(TestCase):
    def test_squid(self):
        for m in range(1,10):
            for w in (.5,1.,2.):
                for bb in (4,6):
                    state=SquidRound(frozenset(range(m+1,10)),bb)
                    self.assertAlmostEqual(forecast(state,[w]+[1]*8)['transfer'][1],transfer(m,w,bb))
    def test_odds(self):
        for f in (0.,.2,.8,1.):
            a,b=[1.]*3,[1.]*3
            adjust(a,f,True)
            adjust(b,f,False)
            for x,y,k in zip(a,b,ODDS):
                self.assertAlmostEqual(f*x+(1-f)*y,1.)
                self.assertAlmostEqual(y/x,k)
    def test_cold(self):
        for r in (classic('preflop'),small(classic('flop',8)),classic('turn',3),classic('river',2)):
            q=run(r,refine=False,samples=32)
            check(q)
            self.assertFalse(q['baseline']['history_available'])
            self.assertEqual(len(q['baseline']['columns']),9)
            self.assertEqual(estimate(q,display)['level'],'B')
    def test_fallback(self):
        with patch('poker_ai_pro.solve73.solve',side_effect=ArithmeticError('bad basis')):
            q=run(classic('preflop'),refine=False,samples=32)
            self.assertEqual(estimate(q,display)['level'],'C')
            self.assertFalse(q['baseline']['formal'])
    def test_exact(self):
        for name,r in list(cases())[:2]:
            q=run(r)
            check(q)
            self.assertEqual(q['baseline']['method'],'conditional_enumeration')
            self.assertEqual(q['actions'][1]['total_ev'],112 if name=='win' else 15)
    def test_disagreement(self):
        q=dict(samples=32,paired71=dict(samples=32,overlap=False),baseline=dict(level='B',method='restricted_maximin'),
            actions=[dict(action='CHECK',target=0,total_ev=0,policy_weight=1,stress_min=0),
                     dict(action='BET',target=100,total_ev=12,policy_weight=0,stress_min=-12)])
        d=estimate(q,lambda _: 'test')
        self.assertTrue(d['criterion_changed'])
        self.assertFalse(d['sampling_overlap'])
