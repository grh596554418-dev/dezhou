import preflop_study as p
from collections import Counter
import unittest
class Study(unittest.TestCase):
 def test_cards(self):
    self.assertEqual(Counter(map(len,p.groups.values())),{6:13,4:78,12:78})
    allcards=dict.fromkeys(p.classes,1)
    self.assertEqual(len(p.expand(allcards)),1326)
    self.assertEqual(len(p.expand(allcards,['Ac','Ts'])),1225)
    self.assertEqual(len(list(p.joint([{'AA':1},{'AA':.5}]))),6)
    self.assertEqual(sum(x for _,x in p.joint([{'AA':1},{'AA':.5}])),3)
    for bad in [{'AA':1,'AsAd':1},{'AA':1.1},{'AdAd':1}]:
        with self.assertRaises(ValueError):p.expand(bad)
 def test_scope(self):
    k=p.config(p.scenarios[0])
    self.assertEqual(p.select(k['range_rows'],'BB',[0]*6)['AA'],1)
    with self.assertRaises(ValueError):p.select(k['range_rows'],'BB',[0]*5)
    self.assertEqual(p.query(k,'AsAh'),p.query(k,'AA'))
    self.assertIsNone(p.query(dict(k,starting_stack_each=124),'AA'))
 def test_replay(self):
    a=p.json.loads((p.root/'equity.json').read_bytes())
    self.assertEqual(a['source'],p.hashlib.sha256(p.Path(p.__file__).read_bytes()).hexdigest())
    for j,v in enumerate(a['vs']):
        self.assertEqual(sum(r[j][0] for r in a['matrices'][0]),len(p.groups[v])*1225)
    with p.sqlite3.connect(p.db.resolve().as_uri()+'?mode=ro',uri=True) as db:
        for s in p.scenarios:
            k=p.config(s)
            obj=p.json.loads(db.execute('select payload from study where id=?',(p.digest(k),)).fetchone()[0])
            train=p.solve(k,p.np.array(a['matrices'][0]),a['vs'])
            self.assertEqual(train,obj['train'])
            self.assertEqual(p.solve(k,p.np.array(a['matrices'][1]),a['vs'],train),obj['test'])
