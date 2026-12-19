import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory
import research56 as r
class Index(unittest.TestCase):
 def test_all(self):
    with r.db() as c:
        self.assertEqual(c.execute('pragma integrity_check').fetchone()[0],'ok')
        for p,h in c.execute('select * from asset'):
            self.assertEqual(r.sha((r.R/p).read_bytes()),h)
        for i,status in c.execute('select id,status from study'):
            a=r.inspect(i)
            z=r.exact(a['conditions'])
            self.assertEqual('policy' in z,status=='research')
            self.assertIsNone(z['recommendation'])
 def test_cut(self):
    k=r.inspect('extra/5')['conditions']
    for bad in [dict(k,street='turn'),dict(k,rules=dict(k['rules'],cap=19)),dict(k,board=['As','Ks','Qs']),dict(k,future='river'),dict(k,showdown={}),dict(k,active=5.0),dict(k,actor=None),dict(k,prefix=[]),dict(k,game='classic-squid')]:
        self.assertEqual(r.exact(bad)['status'],'NO_MATCH')
    for f in k:
        self.assertNotIn('policy',r.exact({t:v for t,v in k.items() if t!=f}))
    with TemporaryDirectory() as d, patch.object(r,'R',r.Path(d)):
        self.assertEqual(r.exact(k)['status'],'STALE_SOURCE')
 def test_isolated(self):
    for i in ('55/5/hero_missing','55/9/three_left','raise/6','position/3'):
        k=r.inspect(i)['conditions']
        self.assertNotIn('policy',r.exact(k))
        self.assertNotIn(i,[x['id'] for x in r.similar(k)])
    z=r.similar(r.inspect('extra/5')['conditions'])
    self.assertTrue(z)
    self.assertTrue(all(v['ev_error'] is None and 'policy' not in v for v in z))
