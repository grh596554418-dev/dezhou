"""Coverage, not empirical calibration. All fixture outputs are conditional on modeled responses."""
import json,sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from poker_ai_pro.g54_offline_tree import evaluate
from tests.spots55 import spots


def check(item):
    name,r=item
    m=evaluate(r,samples=1000,seed=55,multiway_baseline=True)
    assert m['status']=='approximate',(name,m)
    s=r['input_snapshot']['state']
    assert abs(sum(x['share'] for x in m['equity'].values())-1)<1e-9
    for a in m['actions']:
        assert abs(sum(a['seat_chip_ev'].values())+a['average_rake']-s['pot'])<1e-7
    return name,m


def historical(r):
    a=evaluate(r,samples=8,seed=55,multiway_baseline=True)
    if a['status']=='unknown':
        return a['reason']
    for t in a['actions']:
        assert any(x['action_type']==t['action'] and x['min_amount']<=t['target']<=x['max_amount'] for x in r['legal_actions'])
    return None

if __name__=='__main__':
    folder=Path('poker_ai_pro_reports')
    with ProcessPoolExecutor(max_workers=5) as pool:
        results=dict(pool.map(check,spots()))
        all_rows=[x for d in results.values() for x in d['actions']]
        print('cases',len(results),len(all_rows),'high SE',sum(x['high_sampling_error'] for x in all_rows),flush=True)
        (folder/'spots55.json').write_text(json.dumps(results,indent=2,allow_nan=False),encoding='utf8')
        stats={}
        for label in 'ab':
            p,=Path(sys.argv[1]).glob('*v47_final_'+label+'/panel.p2g54.jsonl')
            records=[r for r in map(json.loads,p.read_bytes().splitlines()) if r['ledger_status']=='READY']
            errors=[(r['input_snapshot']['replay']['frame'],e) for r,e in zip(records,pool.map(historical,records)) if e]
            stats[label]=dict(total=len(records),errors=errors)
            print(label,stats[label],flush=True)
        (folder/'history55.json').write_text(json.dumps(stats,indent=2),encoding='utf8')
