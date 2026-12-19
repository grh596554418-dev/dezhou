import json,unittest
from copy import deepcopy
from poker_ai_pro.post_baseline53 import run,analyze
from poker_ai_pro.g54_offline_tree import evaluate
from tests.post_spots53 import post

class Post53(unittest.TestCase):
    def test_no_future(self):
        r=post('turn',4,True,True)
        a=run(r,32)
        d=deepcopy(r)
        d.update(showdown=['2s','3d'],winner=1,future_board=['4s'])
        rep=d['input_snapshot']['replay']
        rep.update(winner=3,future_actions=[{'seat':5}],river='6s')
        self.assertEqual(run(d,32),a)
        rep['panel_route'][-1]['evidence']='1:99999:future'
        self.assertEqual(analyze(d,samples=10)['status'],'unknown')
        d=deepcopy(r)
        d['input_snapshot']['state']['visible_cards'].append('6h')
        self.assertEqual(analyze(d,samples=10)['status'],'unknown')

    def test_identical_pot(self):
        left,right=[post('river',2,False,True,lead=s) for s in ('flop','turn')]
        self.assertEqual(left['input_snapshot']['state'],right['input_snapshot']['state'])
        a,b=[run(r,96) for r in (left,right)]
        self.assertNotEqual(a['ranges']['comparisons'],b['ranges']['comparisons'])
        self.assertNotEqual(a['actions'],b['actions'])

    def test_three_streets(self):
        for n in range(2,10):
            for s in ('flop','turn','river'):
                r=post(s,n,facing=n!=2)
                a=evaluate(r,samples=8,postflop_baseline=True)
                json.dumps(a,allow_nan=False)
                self.assertEqual(a['status'],'approximate',a.get('reason'))
                self.assertEqual(len(a['spr']),n-1)
                if n==2:
                    self.assertEqual(a['heads_up_reference']['status'],'restricted')
                for x in a['actions']:
                    self.assertAlmostEqual(x['chip_ev'],x['checkdown_ev']+x['future_upside']-x['future_downside'])
                    if s=='river':
                        self.assertEqual(x['future_upside']+x['future_downside'],0)

    def test_squid(self):
        r=post('flop',9)
        r['input_snapshot']['replay']['game']='classic-squid'
        self.assertTrue(all(x['combined_ev'] is None for x in run(r,12)['actions']))
        r['input_snapshot']['state'].update(squid_remaining=1,squid_owners=['present']*7+['absent']*2)
        self.assertTrue(all(x['combined_ev'] is not None for x in run(r,12)['actions']))
