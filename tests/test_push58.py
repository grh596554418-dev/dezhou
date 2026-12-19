import unittest
from unittest.mock import patch
from poker_ai_pro import push58


class PushCatalog(unittest.TestCase):
    def test_samples(self):
        cases=list(push58.cases())
        self.assertEqual(len(cases),16)
        for q,level in cases:
            a=push58.lookup(q)
            self.assertEqual(a['level'],level)
            self.assertEqual(len(a['policy']),169)
            self.assertTrue(all(0<=p<=1 for p in a['policy'].values()))
            self.assertEqual(a['action'],'jam' if q['actor']=='SB' else 'call')
            self.assertLess(a['certificate']['gap_bb'],.001)
            self.assertEqual(push58.lookup(dict(q,hero_class='AA'))['policy'],{'AA':a['policy']['AA']})

    def test_reject(self):
        q=next(push58.cases())[0]
        for k,v in dict(depth_after_ante_bb=21,ante=0,actor='BB',rate=.03,dealt=9,hero_class='AsAd',bb=True).items():
            self.assertEqual(push58.lookup(dict(q,**{k:v}))['level'],'miss')
        with patch.object(push58,'LP_SHA','bad'):
            self.assertEqual(push58.lookup(q)['level'],'miss')
