"""Independent held-out hero deviation test, no training examples."""
import solve as s
import numpy as np
import json
from pathlib import Path
from hashlib import sha256
here=Path(__file__).resolve().parent

def score(item,result,bank,seed):
    rng=np.random.default_rng(seed)
    ranks,buckets=bank
    n=len(ranks)
    H=np.array(result['hero_buckets'])
    assert np.allclose(H.sum(1),1) and H.min()>=0
    out=[]
    for (seats,chip,fish),response in zip(s.build(item['decision'],ranks),result['response_buckets'],strict=True):
        assert (seats+1).tolist()==response['seats']
        weights=np.array(response['weights'])
        if len(seats):assert np.allclose(weights.sum(2),1) and weights.min()>=0
        masks=np.zeros(n,dtype=int)
        for k,i in enumerate(seats):
            masks+=(rng.uniform(size=n)<weights[k,buckets[:,i],1]).astype(int)<<k
        out.append(chip[masks,np.arange(n),0]+fish[masks,np.arange(n),0])
    U=np.stack(out,axis=1)
    return U-(H[buckets[:,0]]*U).sum(1,keepdims=True)

def report():
    data=(s.ROOT/'poker_ai_pro_reports/requests49.json').read_bytes()
    items=json.loads(data)
    paths=list((here/'results').glob('*.json'))
    lookup={i['id']:i for i in items['requests']}
    assert len(paths)==len(lookup)==78
    assert not any(i['id'] in lookup for i in items['quarantined'])
    banks=[s.deal(2048,seed) for seed in [6011,6012]]
    rows=[]
    source=sha256((here/'solve.py').read_bytes()).hexdigest()
    for k,path in enumerate(sorted(paths)):
        obj=json.loads(path.read_bytes())
        cfg=obj['config']; result=obj['result']
        assert not cfg['formal'] and cfg['source_sha256']==source and cfg['input_sha256']==s.digest(data)
        assert result['id']==path.stem
        item=lookup[path.stem]
        assert item['status']=='hypothesis_only'
        select,confirm=[score(item,result,b,71000+k*2+j) for j,b in enumerate(banks)]
        b0,b1=[bank[1][:,0] for bank in banks]
        picks=np.array([select[b0==i].mean(0).argmax() for i in range(s.K)])
        delta=confirm[np.arange(len(confirm)),picks[b1]]
        rows.append(dict(id=path.stem,position=item['decision']['position'],delta=float(delta.mean()),
                         se=float(delta.std(ddof=1)/np.sqrt(len(delta))),mean_tv=result['mean_tv']))
        if k%20==0:print(k,flush=True)
    q={key:np.percentile([r[key] for r in rows],[0,50,95,100]).tolist() for key in ('delta','se','mean_tv')}
    print(q)
    summary=dict(formal=False,quantiles_min_median_p95_max=q,seeds=[6011,6012],cases=rows)
    (here/'audit.json').write_bytes(s.encode(summary))
if __name__=='__main__': report()
