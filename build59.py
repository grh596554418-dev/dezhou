"""Frozen offline challenge set. Do not rewrite any original observation."""
from pathlib import Path
from collections import Counter
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor,as_completed
import json,sys,time
from poker_ai_pro.retrieval58 import _validated,_hash
from tests.spots55 import table

def source(root):
    for label in 'ab':
        f,=root.glob('*v47_final_'+label+'/panel.p2g54.jsonl')
        for r in map(json.loads,f.read_bytes().splitlines()):
            if r['ledger_status']=='READY':
                yield label,r

def full(r,left):
    new=deepcopy(r)
    snap=new['input_snapshot']
    snap['state']['squid_remaining']=left
    if 'observed_squid' in snap['replay']:
        snap['replay']['observed_squid']['remaining']=left
    return new

def cases(root):
    seen=set()
    for _,r in source(root):
        s=r['input_snapshot']['state']
        try:b,p,menu,k=_validated(r)
        except ValueError:continue
        if len(b.ledger.dealt)!=9 or k['game']!='classic-squid' or s['squid_remaining'] is not None:continue
        if len(k['owners'])!=9 or not set(k['owners'])<={'present','absent'}:continue
        left=8-k['owners'].count('present')
        if not 1<=left<=8: continue
        new=full(r,left)
        key=_hash(_validated(new)[3])
        if key in seen:continue
        seen.add(key)
        yield key,'counterfactual',new
    for street in ('preflop','flop','turn','river'):
        for left in range(1,9):
            r=table(9,street)
            s=r['input_snapshot']
            s['replay']['game']='classic-squid'
            s['state'].update(squid_owners=['absent']*(left+1)+['present']*(8-left),squid_remaining=left)
            yield _hash(_validated(r)[3]),'synthetic',r

def short_jobs():
    from tests.short59 import short_cases
    for label,r in short_cases():
        yield _hash(_validated(r)[3]),'short',r

def compute(item):
    key,origin,r,n=item
    b,p,m,k=_validated(r)
    pre=k['street']=='preflop'
    if pre:from poker_ai_pro.matrix59 import solve
    else:from poker_ai_pro.stress59 import solve

    rows=[solve(r,samples=n,seed=seed) for seed in ((13759,2013759) if len(sys.argv)>3 else (59,1000062))]
    return dict(key=key,origin=origin,street=k['street'],active=len(k['active']),left=k['remaining_squid'],rows=rows)
if __name__=='__main__':
    short=sys.argv[1]=='short'
    jobs=list(short_jobs() if short else cases(Path(sys.argv[1])))
    print(Counter((o,r['input_snapshot']['state']['street']) for _,o,r in jobs),flush=True)
    if len(sys.argv)==2:sys.exit()
    pilot=json.loads(Path(sys.argv[3]).read_bytes()) if len(sys.argv)>3 else {}
    def size(t):
        pre=t[2]['input_snapshot']['state']['street']=='preflop'
        if short:return 16384 if pre else 4096
        if not pilot:return 4096 if pre else 1024
        sigma=pilot[t[0]]['weighted_error']
        return min(65536 if pre else 4096,max(4096 if pre else 1024,round((4096 if pre else 1024)*(sigma/1.22)**2)))
    jobs=[(*j,size(j)) for j in jobs]
    jobs.sort(key=lambda x:x[-1]* (1 if x[2]['input_snapshot']['state']['street']=='preflop' else 12),reverse=True)
    path=Path(sys.argv[2])
    done={json.loads(s)['key'] for s in path.read_bytes().splitlines()} if path.exists() else set()
    t=time.perf_counter()
    with path.open('a') as out,ProcessPoolExecutor(max_workers=4 if short else 10) as pool:
        todo={pool.submit(compute,j):j[0] for j in jobs if j[0] not in done}
        for i,f in enumerate(as_completed(todo)):
            try:x=f.result()
            except Exception as exc:
                print(todo[f][:8],repr(exc),flush=True)
                continue
            print(json.dumps(x,allow_nan=False),file=out,flush=True)
            if i%15==0:print(i+1,round(time.perf_counter()-t),flush=True)
