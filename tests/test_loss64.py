from copy import deepcopy
from unittest import TestCase
from poker_ai_pro.loss64 import summarize


def batch(seed, values, se=0):
    return dict(seed=seed,samples=400,
                actions=[dict(action='BET',target=i+5,combined_ev=x) for i,x in enumerate(values)],
                paired=[dict(i=i,j=j,delta=x-y,se=se)
                        for i,x in enumerate(values) for j,y in enumerate(values) if i<j])


class Loss64Test(TestCase):
    def test_parallel_changes(self):
        x = summarize(batch(1,[20.5,20.3,12]),batch(2,[-79.5,-79.7,-88]))
        self.assertEqual(x['classification'],'near_optimal')
        self.assertEqual([m['target'] for m in x['near_optimal']],[5,6])
        for row,gap in zip(x['losses'],[0,.2,8.5]):
            for k in ('low','high','estimate'):
                self.assertAlmostEqual(row[k],gap)
        self.assertIsNone(x['recommendation'])
        self.assertIs(x['formal'],False)

    def test_exact_tie_and_clear_winner(self):
        tie = summarize(batch(7,[8,8]),batch(8,[8,8]),epsilon=0)
        self.assertEqual(tie['classification'],'near_optimal')
        self.assertEqual(len(tie['near_optimal']),2)
        win = summarize(batch(7,[1,5,2],.1),batch(8,[1,5,2],.1))
        self.assertEqual(win['classification'],'clear_best')
        self.assertEqual(win['near_optimal'],[dict(action='BET',target=6)])
        self.assertAlmostEqual(win['losses'][0]['high'],4+.1*win['z'])

    def test_overlap_does_not_establish_equivalence(self):
        wide = summarize(batch(1,[10,10.1],1),batch(2,[10,10.1],1))
        self.assertEqual(wide['classification'],'insufficient')
        self.assertEqual(wide['near_optimal'],[])
        a,b = batch(1,[1,1.2]),batch(2,[1,.8])
        conflict = summarize(a,b)
        self.assertEqual(conflict['classification'],'insufficient')
        self.assertFalse(conflict['near_optimal'])
        self.assertEqual(summarize(dict(a,samples=399),dict(a,seed=2))['classification'],'insufficient')

    def test_bad_data(self):
        a = batch(1,[1,2,3])
        b = dict(a,seed=2)
        for bad in (None,{},a,dict(b,paired=[]),dict(b,paired=b['paired']*2),
                    dict(b,actions=b['actions']*2),dict(b,street='flop')):
            self.assertEqual(summarize(a,bad)['classification'],'unavailable')
        for key,value in (('se',-1),('se',float('nan')),('delta',99),('i',False)):
            altered = deepcopy(b)
            altered['paired'][0][key] = value
            self.assertEqual(summarize(a,altered)['classification'],'unavailable')
