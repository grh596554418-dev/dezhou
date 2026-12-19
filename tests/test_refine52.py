import unittest
from itertools import product
from unittest.mock import patch
import numpy as np
from poker_ai_pro.pf_refine52 import batch,setup,analyze
from poker_ai_pro.pf_tree52 import play
from poker_ai_pro.pf_pay52 import Cash
from poker_ai_pro.foundation import drop_refund,layer_pots,take_rake,simulation_rules,round_value
from poker_ai_pro.g54.poker_math.settlement import payout
from poker_ai_pro.g54_offline_tree import evaluate
from tests.pf_spots import spots

class Verify(unittest.TestCase):
    def test_cash_scalar(self):
        rng=np.random.default_rng(85)
        for name,r in spots():
            if name=='unopened_9':
                r['input_snapshot']['state'].update(squid_owners=['present']*7+['absent']*2,squid_remaining=1)
                r['input_snapshot']['replay']['game']='classic-squid'
            b,p,moves,_,_,_,_,_=setup(r)
            c=Cash(b,p)
            for move in moves:
                rank=rng.integers(1,5,(12,len(p)))
                path=play(b,move,rng.random(rank.shape),rng.integers(2,size=(len(rank),len(p)-1)))
                chip,bonus,adj=c.settle(path,rank)
                for i in range(len(rank)):
                    active={s for s,x in zip(p,path['active'][i]) if x}
                    wagers=b.ledger.balances('blind','wager')
                    original=wagers.copy()
                    wagers.update(dict(zip(p,map(int,path['wagers'][i]))))
                    drop_refund(wagers,active)
                    pots=layer_pots(b.ledger.balances('ante'),wagers,active,merge=True)
                    _,fees=take_rake(pots,('2c','3c','4c') if len(active)>1 else (),simulation_rules(),[])
                    ranks=dict(zip(p,map(int,rank[i])))
                    for j,s in enumerate(p):
                        expected=payout(pots,fees,ranks,1,s)-wagers[s]+original[s]
                        self.assertEqual(chip[i,j],expected,(name,i,s,move))
                        if c.fish:
                            self.assertAlmostEqual(bonus[i,j],round_value(c.fish.holders,pots[0].eligible,ranks,s))
    def test_all_profiles(self):
        rng=np.random.default_rng(161)
        for name in ('unopened_9','limps','multi_allin_reopened'):
            b,p,moves,_,_,_,_,v=setup(dict(spots())[name])
            c=Cash(b,p)
            ranks=rng.integers(1,4,(40,len(p)))
            values=rng.random(ranks.shape)
            for move in (moves[1],moves[-1]):
                result=batch(b,c,move,values,ranks,v)
                for j,style in enumerate(product((0,1),repeat=len(v))):
                    full=np.zeros(len(p)-1)
                    full[v]=style
                    path=play(b,move,values,full)
                    chip,_,adj=c.settle(path,ranks)
                    chip[:,0]+=adj
                    np.testing.assert_allclose(result[j,:len(p)],chip.sum(axis=0),atol=1e-8)
                    self.assertAlmostEqual(result[j,len(p)+1],sum(chip[:,0]**2),delta=.00001)
    def test_offline(self):
        case=dict(spots())['short_call']
        with patch('sqlite3.connect',side_effect=AssertionError):
            a=evaluate(case,preflop_baseline='v52')
        self.assertEqual(a['status'],'approximate')
        self.assertTrue(all(x['samples']>=4096 for x in a['actions']))
        self.assertEqual(analyze({})['status'],'unknown')
