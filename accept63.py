"""Audit bounded follow-up sampling. No old hand files or DB required."""
from collections import Counter
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from accept62 import challenge
from poker_ai_pro.retrieval58 import retrieve
import json,time

def audit(job):
    name,r,ev=job
    pilot=1024
    cap=8192
    t=time.perf_counter()
    q=retrieve(r,generalize=True,seed=87239,samples=pilot,max_samples=cap)
    g=q['generalization']
    assert q['recommendation'] is None and q['level']=='L3'
    assert g['formal'] is False and g['status'] in ('stable','unstable')
    assert g['samples']<=cap and (g['status']=='stable')==bool(g.get('policy'))
    if g['status']=='stable':
        assert abs(sum(a['probability'] for a in g['policy'])-1)<1e-8
        if 'weighted_error' in g:
            assert max(g['weighted_error'],g['holdout_loss'])<=1.5
        else:
            assert min(g['lower_gaps'])>0
    if ev is not None:
        assert g['status']=='stable' and g['samples']==pilot
    return dict(name=name,status=g['status'],precision=q['precision'],samples=g['samples'],
                elapsed=time.perf_counter()-t,reason=g['reason'],weighted_error=g.get('weighted_error'),
                holdout_loss=g.get('holdout_loss'),policy=g.get('policy'))
if __name__=='__main__':
    assert __debug__
    base=Path('poker_ai_pro_reports')
    previous={x['name']:x['status'] for x in json.loads((base/'before63.json').read_bytes())}
    out=[]
    with ProcessPoolExecutor(max_workers=6) as pool:
        for f in as_completed([pool.submit(audit,j) for j in list(challenge())[::-1]]):
            row=f.result()
            row['old']=previous[row['name']]
            if row['old']=='stable':
                assert row['status']=='stable' and row['samples']==1024
            print(row['name'],row['samples'],row['status'],flush=True)
            out.append(row)
    print(Counter((x['old'],x['status']) for x in out))
    (base/'adaptive63.json').write_text(json.dumps(sorted(out,key=lambda x:x['name']),indent=2,allow_nan=False))
