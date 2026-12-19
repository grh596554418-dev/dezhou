import unittest
from unittest.mock import patch
from tests.post_spots53 import post
from poker_ai_pro.post_baseline53 import run
from poker_ai_pro.response54 import fit
from poker_ai_pro.post54 import analyze_game
from poker_ai_pro.cases54 import cases


def checked(street):
    r=post(street,2,facing=True)
    p=r['input_snapshot']
    s=p['state']
    rep=p['replay']
    s['stacks'][1]+=12
    s['contributions'][1]=0
    s['pot']-=12
    for key in ('panel_route','actions'):
        a=rep[key][-1]
        a.pop('amount')
        a.pop('semantics',None)
        a['kind']='check'
    return r


class Pipeline54(unittest.TestCase):
    def test_projection(self):
        for street in ('flop','turn','river'):
            r=checked(street)
            x=run(r,samples=36)
            self.assertEqual(x['response_model']['status'],'restricted_projection')
            self.assertTrue(all(t['calibrated_draws']==36 for t in x['actions'] if t['action']=='BET'))
            self.assertEqual(x['response_model']['street_spr_calibration']['street'],street)
            self.assertEqual(run(r,samples=4,refined=False)['response_model']['status'],'v53')
    def test_fallback(self):
        with patch('poker_ai_pro.post54.policy',side_effect=ArithmeticError('no convergence')):
            x=run(checked('flop'),samples=6)
            self.assertEqual(x['response_model']['status'],'unresolved_legacy_only')
            self.assertEqual(sum(t['calibrated_draws'] for t in x['actions']),0)
    def test_isolation(self):
        s=next(cases())
        self.assertEqual(analyze_game(s),analyze_game(dict(s,winner=4,turn='Ac',hero_policy=[42],call_policy=[5])))
        with self.assertRaises(ValueError):
            fit([dict(s,split='holdout')])
        self.assertEqual(run(post('flop',5),samples=8)['response_model']['status'],'outside_checked_to_hero_tree')
