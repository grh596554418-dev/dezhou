from common9 import *
import sqlite3
from independent import verify
from catalog9 import read_nodes,find,database
from squid_long6 import Round,opportunity,SEATS,settle,advance
assert __debug__
read=lambda f:json.loads((out/(f+'.json')).read_bytes())
k=verify(json.loads((here/'kuhn.json').read_bytes())['cfr+']['strategy'])
assert abs(k[0]+1/18)<1e-5 and sum(k[1:])<.0001
pre=read('pre')
assert len(pre['buckets'])==169 and len({(r['seat'],r['depth']) for r in pre['rows']})==72
assert all(sum(g['n'] for g in r['policy'])==1326 for r in pre['rows'])
assert read('pre_check')['robust']['all_jam']==0
assert len(read('post3')['cases'])==5
multi=read('post4')['results']
assert {r['n'] for r in multi}==set(range(3,10))
assert all(r['train_seed']!=r['test_seed'] and len(r['policy'])==r['n'] for r in multi)
dev=max(g['gain'] for r in multi for g in r['best_in_sample_deviations'])
post=read('post5')
assert post['changed_turn_and_river_prefix_invariance'] and post['max_policy_delta']>.01
for r in post['routes']:
    for snapshot in r['posteriors']:
        assert all(abs(sum(s.values())-1)<1e-8 for s in snapshot)
rnd=Round(opportunity([1]*9))
for n in range(2,10):
    m=SEATS[:n]
    v=rnd.value(m)
    assert all(abs(x-(i<n)/n)<1e-8 for i,x in enumerate(v['loser']))
    assert abs(sum(v['ev']))<1e-8
    assert advance(m,[1,2],[1])==set(m) and advance(m,[2],[1])==set(m)-{2}
assert settle(9)==[36]*8+[-288]
rows=read_nodes()
assert len(rows)==126
with sqlite3.connect(database.as_uri()+'?mode=ro',uri=True) as c:
    assert c.execute('pragma integrity_check').fetchone()[0]=='ok'
    for ctx,v in c.execute("select context,version from nodes where stage='evidence'"):
        name=json.loads(ctx)['file']
        p=(project/'poker_ai_pro_reports' if name.startswith('squid') else here)/name
        assert sha(p.read_bytes())==v
for q,r in rows:
    assert find(q,rows)[0]=='L1' and all(0<=p<=1 for p in r['bet']+r['call'])
    assert find(dict(q,game='classic_squid'),rows)[0]=='L4'
    assert q['pot']==6+2*int(q['route'].split('/')[0].split('_')[-1])
a=read('audit')
assert sum(s['points'] for s in a['stats'].values())==4015
assert not any(s['strict_upper'] for s in a['stats'].values())
for p,v in a['hashes'].items():
    if Path(p).name=='audit9.py':p=here/'audit9.py'
    assert sha(Path(p).read_bytes())==v,p
m=read('migration')
assert m['count']+m['rejected']==630
assert all(t['loss']>=-1e-9 for t in m['cases'])
save('acceptance.json',dict(kuhn=k,max_multi_deviation_chips=dev,river_gap_max=max(max(r['gap']) for q,r in rows),stats=a['stats'],real_ev=None))
print('PASS',k,dev,max(max(r['gap']) for q,r in rows))
