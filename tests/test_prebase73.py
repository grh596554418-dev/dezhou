from unittest import TestCase
from poker_ai_pro.prebase73 import plan,prior,route
from poker_ai_pro.pf_ranges import hand_class,COMBOS

def run(cards=('As','Ks'),**kw):
    context=dict(position='CO',bb=6,high=6,committed=0,stack=600,pot=36,
                 active=9,raises=0,callers=0,minimum=12,maximum=600)
    return plan(cards,**dict(context,**kw))

class Prebase(TestCase):
    def test_all_combos(self):
        results={}
        for hand in COMBOS:
            data=run(hand)
            self.assertEqual(data,results.setdefault(hand_class(hand),data))
            self.assertAlmostEqual(sum(data['mass'].values()),1.)
        self.assertEqual(len(results),169)
        self.assertGreater(results['AA']['mass']['raise'],results['72o']['mass']['raise'])
        self.assertGreater(run(position='BTN')['mass']['raise'],run(position='UTG')['mass']['raise'])

    def test_routes_and_legal_grid(self):
        self.assertEqual(len({route(r,c) for r,c in [(0,0),(0,1),(1,0),(1,2),(2,0),(3,0),(5,0)]}),7)
        a=run(high=24,pot=60,raises=1,minimum=42,step=7)
        b=run(high=24,pot=108,raises=1,minimum=42,step=7,callers=2)
        self.assertGreater(b['targets'][0],a['targets'][0])
        for t in a['targets']+b['targets']:
            self.assertEqual((t-42)%7,0)
        with self.assertRaises(ValueError):run(maximum=601)

    def test_forced_short_and_free(self):
        a=run(('Ac','Ah'),high=90,raises=2,minimum=None,maximum=None,stack=32)
        self.assertEqual(a['targets'],[])
        self.assertEqual(a['mass']['passive'],1.)
        self.assertEqual(a['call_to'],32)
        self.assertEqual(run(position='BB',committed=6,minimum=None,maximum=None)['mass']['fold'],0.)
        self.assertEqual(run(stack=9,minimum=9,maximum=9)['targets'],[9])

    def test_response(self):
        k,m,t=prior(('As','Ah'),position='BTN',due=200,call=206,minimum=400,active=4,callers=1,
                      raises=3,facing=(130,240,3),total=600,stack=400,last=True,bb=6,all_in=False)
        self.assertEqual(k,'reraise')
        self.assertEqual(m[0],0)
        self.assertAlmostEqual(sum(m),1.)
        self.assertEqual(t,406)
