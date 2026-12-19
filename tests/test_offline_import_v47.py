import json, unittest, hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from offline_node_audit import lookup,key_for

class Imports(unittest.TestCase):
 def setUp(self):
    tmp=TemporaryDirectory()
    self.addCleanup(tmp.cleanup)
    self.d=Path(tmp.name)
    self.records=json.loads(Path(__file__).with_name('offline_solver_fixture.json').read_bytes())
 def write(self,name,value):
    b=json.dumps(value).encode()
    (self.d/name).write_bytes(b)
    return dict(file=name,sha256=hashlib.sha256(b).hexdigest())
 def make(self,r,name='sample',ev=1,change=None):
    k=key_for(r)
    actions={a['action_type']:[a['min_amount']] for a in k['legal']}
    ids=[f'{a}:{x[0]}' for a,x in actions.items()]
    tree=dict(actions=actions,tree={'synthetic':True})
    self.write('tree',tree)
    row=dict(cards=r['input_snapshot']['state']['hero_cards'],frequencies={a:float(i==0) for i,a in enumerate(ids)},ev=dict.fromkeys(ids,ev))
    if change:change(k)
    m=dict(configuration=self.write(name+'.config',dict(decision=k,betting_tree=tree)),result=self.write(name+'.result',dict(combos=[row])),data_class='SYNTHETIC',unit='chips',value_scope='CHIP_ONLY',source='fixture',authorization='fixture',solver_name='fixture',solver_version='1',strategy_version='1',convergence_status='CONVERGED',actual_gap_bb=.01,target_gap_bb=.02)
    self.write(name,m)
    return self.d/name
 def check(self,r,*ps):
    return lookup(r,ps,self.d/'tree',synthetic=True)
 def test_streets(self):
    for r in self.records.values():
        p=self.make(r)
        self.assertEqual(self.check(r,p,p)['status'],'SYNTHETIC_MATCH')
        self.assertEqual(lookup(r,[p],self.d/'tree')['rejected'],{'UNREVIEWED':1})
        self.assertEqual(lookup(r,[p],self.d/'tree',synthetic=True,scope='CLASSIC_SQUID_FULL')['status'],'NO_MATCH')
        self.assertEqual(self.check(r,p,self.make(r,'other',2))['status'],'CONFLICT')
        self.assertEqual(self.check(r,self.make(r,ev=None))['rejected'],{'RANGE_ONLY':1})
 def test_key(self):
    r=self.records['river']
    for field in ['prefix','active','starting_stacks','position','board','rules','game','ante']:
        self.assertEqual(self.check(r,self.make(r,change=lambda k:k.update({field:[]})))['status'],'NO_MATCH')
    p=self.make(r)
    m=json.loads(p.read_bytes())
    m['actual_gap_bb']=1
    self.write(p.name,m)
    self.assertEqual(self.check(r,p)['rejected'],{'UNCONVERGED':1})
 def test_future(self):
    r=self.records['preflop']
    a=r['input_snapshot']['replay']
    a['actions'][-1]['frame']=a['frame']+1
    with self.assertRaisesRegex(ValueError,'FUTURE_ACTION'):key_for(r)

