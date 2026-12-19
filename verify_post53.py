"""Offline validation of real decision inputs and paired synthetic scenarios."""
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json,sys
from poker_ai_pro.post_baseline53 import analyze
from tests.post_spots53 import post


def check(row):
    out=analyze(row,samples=16)
    if out['status']=='unknown':
        return out
    for t in out['actions']:
        assert any(m['action_type']==t['action'] and m['min_amount']<=t['target']<=m['max_amount'] for m in row['legal_actions'])
    return dict(status=out['status'],reference=out['heads_up_reference']['status'])


def paired(item):
    street,n,raise_first=item
    r=post(street,n,raise_first)
    a=analyze(r,samples=1200)
    assert a['status']=='approximate',a
    return dict(street=street,n=n,raised=raise_first,share=a['showdown_share'],reference=a['heads_up_reference'],
                comparisons=a['ranges']['comparisons'],actions=a['actions'])


if __name__=='__main__':
    root=Path(sys.argv[1])
    results={}
    with ProcessPoolExecutor(max_workers=5) as pool:
        for label in 'ab':
            path,=root.glob('*v47_final_'+label+'/panel.p2g54.jsonl')
            rows=[r for r in map(json.loads,path.read_bytes().splitlines()) if r['ledger_status']=='READY'
                  and r['input_snapshot']['state']['street']!='preflop']
            counts=Counter()
            errors=[]
            for r,a in zip(rows,pool.map(check,rows)):
                state=r['input_snapshot']['state']
                counts[state['street']+'_'+a['status']]+=1
                if a['status']=='unknown':
                    errors.append([r['input_snapshot']['replay']['frame'],a['reason']])
            results[label]=dict(counts=counts,errors=errors)
            print(label,counts,errors,flush=True)
        cases=[(s,n,v) for s in ('flop','turn','river') for n in (2,4,9) for v in (False,True)]
        data=list(pool.map(paired,cases))
    for a,b in zip(data[::2],data[1::2]):
        assert a['comparisons']!=b['comparisons']
    results['paired']=data
    Path(sys.argv[2]).write_text(json.dumps(results,allow_nan=False,indent=2),encoding='utf8')
