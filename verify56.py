"""Reconcile the distributed primary draws against the frozen v55 pilot."""
import json,math,statistics,sys
from collections import Counter
from pathlib import Path
from statistics import NormalDist
out=Path('poker_ai_pro_reports')
old=json.loads((out/'spots55.json').read_bytes())
data=[json.loads(s) for s in Path('raw56.jsonl').read_bytes().splitlines()]
if len(data)<314:
    print(len(data),sum(x['job'][4] for x in data),sum(x['row']['high_sampling_error'] for x in data))
    sys.exit(1)
from poker_ai_pro.precision56 import assemble,plan
from tests.spots55 import spots
records=dict(spots())
results={}
lookup={(x['job'][0],x['job'][1]):x for x in data}
assert len(lookup)==len(data)==314
for name,p in old.items():
    rows=[]
    for i,a in enumerate(p['actions']):
        x=lookup[name,i]
        _,_,kind,target,n,seed=x['job']
        b=dict(x['row'], samples=n, seed=seed)
        assert [kind,target]==[a['action'],a['target']]==[b['action'],b['target']]
        assert plan(a,6)==n and seed==55+(i+1)*1000003
        assert (b['standard_error']>1.5)==b['high_sampling_error']
        assert abs(sum(b['seat_chip_ev'].values())+b['average_rake']-records[name]['input_snapshot']['state']['pot'])<1e-6
        rows.append(b)
    r=assemble(p,rows,6)
    top=max(rows,key=lambda b:b['combined_ev'])
    z=NormalDist().inv_cdf(1-.025/math.comb(len(rows),2))
    clear=all((top['combined_ev']-b['combined_ev'])>z*math.hypot(top['standard_error'],b['standard_error']) for b in rows if b is not top)
    clear=clear and all(not b['high_sampling_error'] for b in rows)
    assert bool(r['ranking']['winner'])==clear,(name,r['ranking'])
    if clear:
        assert r['ranking']['winner']==dict(action=top['action'],target=top['target'])
    results[name]=r
def stats(cases):
    rows=[b for r in cases.values() for b in r['actions']]
    e=[a['standard_error'] for a in rows]
    return dict(count=len(rows),over=sum(a['high_sampling_error'] for a in rows),median=statistics.median(e),maximum=max(e),p95=sorted(e)[math.ceil(.95*len(e))-1])
summary=dict(before=stats(old),after=stats(results),decisions=Counter(v['ranking']['status'] for v in results.values()),main_draws=sum(x['job'][4] for x in data),worker_seconds=sum(x['seconds'] for x in data))
for street in ['preflop','flop','turn','river']:
    summary[street]=stats({k:v for k,v in results.items() if v['street']==street})
print(summary)
(out/'spots56.json').write_text(json.dumps(dict(summary=summary,cases=results),indent=2,allow_nan=False),encoding='utf8')

