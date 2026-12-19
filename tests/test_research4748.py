import unittest
from research47 import *
from research48 import verify
from verify4748 import stress
class Research(unittest.TestCase):
 def test_masks(self):
    for code,e in json.loads((out/'multi.json').read_bytes())['cases'].items():
        n=int(code);z=np.load(out/f'n{n}.npz')
        for tag in ('exact','sample'):
            sol=e[tag]
            self.assertEqual(len(sol['policy']),2*(2**(n-1)-1))
            for j,t in enumerate(sol['evaluation']):
                self.assertEqual(t,verify(z['values'][j],z['check'][j],sol))
                for i,b in enumerate(t['branches']):
                    self.assertEqual(len(b['gain']),n-1)
                    for s in range(n-1):
                        paths=z['values'][j,i,:,s+1]
                        for bit in range(2**(n-1)):
                            if not bit&(1<<(n-2-s)):self.assertAlmostEqual(paths[bit],0)
 def test_reach(self):
    d=json.loads((out/'preflop.json').read_bytes())
    a=np.load(out/'strata.npz')
    for n in d['nodes']:
        self.assertTrue(min(n['weights'])>0 and len(n['weights'])==169)
        for size,folds in n['fixed_folds'].items():
            for seat in folds:self.assertLess(dict(n['prefix']).get(seat,{'SB':3,'BB':6}.get(seat,0)),int(size))
        v=stress(n,a['train'],a['test'])
        if n['name'] in ('open','limps'):
            self.assertEqual(v[n['actions'][-2]],'unreached')
            self.assertGreater(v[n['actions'][-1]]['response_gain'],0)
