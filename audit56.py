import json,time,math
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from tests.spots55 import spots
from poker_ai_pro.multi55 import run
out=Path("poker_ai_pro_reports")
records=dict(spots())
def worker(j):
    name,i,kind,target,n,seed=j
    t=time.perf_counter()
    r=run(records[name],samples=n,seed=seed,focus=(kind,target))
    row=next(a for a in r['actions'] if (a['action'],a['target'])==(kind,target))
    assert abs(sum(row['seat_chip_ev'].values())+row['average_rake']-records[name]['input_snapshot']['state']['pot'])<1e-6
    return dict(job=j,row=row,seconds=time.perf_counter()-t)
if __name__=="__main__":
    old=json.loads((out/'spots55.json').read_bytes())
    jobs=[]
    for name,r in old.items():
        for i,a in enumerate(r['actions']):
            n=max(1000,min(300000,math.ceil(1000*(a['standard_error']/(.19*6))**2)))
            jobs.append((name,i,a['action'],a['target'],n,55+1000003*(i+1)))
    jobs.sort(key=lambda j:j[4]*old[j[0]]['active']*(1 if 'river' in j[0] else 2),reverse=True)
    start=time.perf_counter()
    print(len(jobs),sum(x[4] for x in jobs),flush=True)
    with ProcessPoolExecutor(max_workers=13) as p,Path('raw56.jsonl').open('w') as f:
        for i,fut in enumerate(as_completed([p.submit(worker,j) for j in jobs])):
            print(json.dumps(fut.result(),allow_nan=False),file=f,flush=True)
            if i%20==0: print(i+1,round(time.perf_counter()-start),flush=True)
    print('elapsed',time.perf_counter()-start)
