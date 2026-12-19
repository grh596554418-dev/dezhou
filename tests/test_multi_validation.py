import unittest
from offline_multi import *
class Multi(unittest.TestCase):
 def test_unknown(self):
    self.assertIsNone(utility([1],[1,2],None))
    self.assertIsNone(terminal(None))
    for s in range(1,10):
        p=terminal(s)
        self.assertEqual((p[s-1],p.count(36),sum(p)),(-288,8,0))
    self.assertEqual(utility([1],[1,2],'solo_main')[1],-288)
    self.assertEqual(utility([1,2],[1,2],'solo_main')[1],-126)
 def test_population(self):
    for n in range(3,10):
        for pre in (True,False):
            b=boards(n,pre,71,1)[0]
            x=play(n,b,60 if pre else 12,pre=pre,full=True)
            self.assertEqual(len(x['layers'][0]['eligible']),n)
            if pre:
                self.assertEqual(x['gross'],63*n-24)
                self.assertEqual(x['layers'][0]['gross'],39*n)
                self.assertNotIn(2,x['layers'][1]['eligible'])
 def test_deviation(self):
    f=json.loads((root/'multi.json').read_bytes())['four']
    for i,row in enumerate(f['ev']):
        for s in range(4):
            self.assertAlmostEqual(f['gains'][i][s],max(0,f['ev'][i^(8>>s)][s]-row[s]))
