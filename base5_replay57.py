"""Aggregate checks only. No names, cards or account identifiers exported."""
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json,sys
from poker_ai_pro.g54_offline_tree import evaluate

def test(r):
    a=evaluate(r,multiway_baseline=True,samples=8,seed=55)
    if a['status']=='unknown':
        return ('blocked',a['reason'],[])
    return ('known' if a['actions'][0]['combined_ev'] is not None else 'missing',None,
        [(x['action'],x['target'],x['chip_ev'],x['combined_ev']) for x in a['actions']])

if __name__=='__main__':
    result={}
    with ProcessPoolExecutor(max_workers=5) as p:
        for label in 'ab':
            src,=Path(sys.argv[1]).glob('*v47_final_'+label+'/panel.p2g54.jsonl')
            rows=[r for r in map(json.loads,src.read_bytes().splitlines()) if r['ledger_status']=='READY']
            print(label,len(rows),Counter(x['input_snapshot']['replay']['game'] for x in rows),flush=True)
            result[label]=list(p.map(test,rows))
            print(Counter(t[0] for t in result[label]),flush=True)
    Path(sys.argv[2]).write_text(json.dumps(result,allow_nan=False))
