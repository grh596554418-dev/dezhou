"""Independent resampling of changed decisions. Conditional on the current model."""
from replay82 import groups,verify_matrix,run_pinned,estimate,display,Path,json,history_sha,ProcessPoolExecutor
import sys
def check(job):
    (m,r,db),delta=job
    q=run_pinned(r,db,seed=521,refine=False,sampling_risk=True,samples=4800)
    d=estimate(q,display,require_verified=True)
    b=q['baseline']
    assert b['input_sha256']==delta['input'] and d['verify81']['status']=='verified'
    def describe(choice):
        return next((dict(neutral=x['total_ev'],chip=x['chip_ev'],worst=x['stress_min'],weight=x['policy_weight']) for x in q['actions'] if [x['action'],x['target']]==choice),None)
    row=d['actions'][0]
    winner=[row['action'],row['target']]
    return dict(key=delta['key'],input=delta['input'],bb=r['input_snapshot']['replay']['blinds'][1],before=delta['previous'],after=delta['current'],repeat=winner,old_action=describe(delta['previous']),new_action=describe(delta['current']),repeat_action=describe(winner),label=d['confidence']['label'],error=verify_matrix(q))
if __name__=="__main__":
    root=Path(sys.argv[1])
    ref=json.loads(Path('poker_ai_pro_reports/delta98.json').read_bytes())
    jobs,_,_=groups(root)
    selected={r['input']:r for r in ref['runs'] if r['transition'] in ('action','size') or r['key'] in ref['newly_high']}
    items=[(j,selected[j[0]['input']]) for j in jobs if j[0]['input'] in selected]
    assert len(items)==len(selected) and __debug__
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows=list(pool.map(check,items))
    assert history_sha(root/'poker_ai_pro_history.sqlite')==ref['history_sha']
    Path(sys.argv[2]).write_text(json.dumps(dict(seed=521,n=4800,rows=rows),indent=1),encoding='utf8')
    print(len(rows))
