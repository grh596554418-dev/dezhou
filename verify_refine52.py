"""Run from project root, Python 3.11 with NumPy."""
import json,time,sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tests.pf_spots import spots
from poker_ai_pro.pf_refine52 import compute,setup

def run(item):
    name,r=item
    t=time.perf_counter()
    a=compute(r,seed=52 if len(sys.argv)<3 else 104)
    assert [(x['action'],x['target']) for x in a['actions']]==setup(r)[2]
    assert abs(sum(x['policy'] for x in a['actions'])-1)<1e-7
    high=sum(t['high_sampling_error'] for t in a['actions'])
    print(name,len(a['actions']),high,round(a['solution']['gap'],5),round(time.perf_counter()-t,1),flush=True)
    return name,dict(actions=a['actions'],profiles=a['profiles'],gap=a['solution']['gap'],
                     hero=r['input_snapshot']['state']['hero_cards'],seed=a['seed'],
                     method=a['solution']['method'],warnings=a['warnings'])

if __name__=='__main__':
    fixtures=list(spots())
    if len(sys.argv)>2:
        hands=['7c 2d','Qh Qs','Tc 9c','As Ac','5c 5d','9d 8d','Kd Jc','Ah 5h']
        for i,(_,r) in enumerate(fixtures):
            r['input_snapshot']['state']['hero_cards']=hands[i%len(hands)].split()
    fixtures.sort(key=lambda x:len(setup(x[1])[-1]),reverse=True)
    with ProcessPoolExecutor(max_workers=5) as pool:
        data=dict(pool.map(run,fixtures))
    rows=[x for d in data.values() for x in d['actions']]
    high=sum(x['high_sampling_error'] for x in rows)
    assert len(rows)==229
    print('total',len(rows),'high',high)
    Path(sys.argv[1]).write_text(json.dumps(dict(high=high,count=len(rows),fixtures=data),indent=2,allow_nan=False),encoding='utf8')
