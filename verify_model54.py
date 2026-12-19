"""Read-only independent dev/holdout replay. No solution fields supplied to model."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from statistics import mean
import json,sys
import numpy as np
from poker_ai_pro.post_ref53 import coefficients
from poker_ai_pro.model54 import estimate
from poker_ai_pro.cases54 import cases
from poker_ai_pro.response54 import calls,FILE

def metrics(a,truth,prior):
    n=np.arange(len(a))
    return dict(mae_bb=float(prior@np.mean(abs(a-truth),axis=1)),
                loss_bb=float(prior@(truth.max(axis=1)-truth[n,a.argmax(axis=1)])))

def compare(item):
    case,ref=item
    assert all(case[k]==ref[k] for k in case)
    # No IDs, split labels, solution, or lookup keys used by the finite-game computation.
    query={k:case[k] for k in ('hero','villain','pot_bb','bets_bb','board','effective_bb')}
    predicted=estimate(query)
    truth=np.asarray(ref['hero_action_ev_bb'])
    prior=np.asarray(ref['hero_prior'])
    base,delta=coefficients(query)
    def payoff(y):
        a=base.copy()
        a[:,1:]+=np.einsum('hav,va->ha',delta[:,1:],np.asarray(y))
        return a/prior[:,None]
    y=predicted['call_policy']
    actual=payoff(y)
    assert np.max(abs(actual-predicted['hero_action_ev_bb']))<1e-6
    x=np.asarray(predicted['hero_policy'])
    upper=actual.max(axis=1)@prior
    lower=(x*base).sum()+np.minimum(0,np.einsum('ha,hav->va',x,delta)).sum()
    assert abs(upper-lower-predicted['gap_bb'])<1e-6
    fast=np.column_stack([calls(case['board'],case['villain'],b/case['pot_bb']) for b in case['bets_bb']])
    proof=ref['proof']
    return dict(id=case['id'],street=case['street'],split=case['split'],
        solver_gap_bb=float(upper-lower),reference_gap_bb=proof['gap_bb'],
        lp_value_error_bb=abs(float(predicted['value_bb'])-proof['lp_bb']),
        model=metrics(actual,truth,prior),light=metrics(payoff(fast),truth,prior),
        old=dict(mae_bb=proof['fallback_response_ev_mae_bb'],loss_bb=proof['fallback_response_best_reply_cost_bb']))

def summary(rows):
    out=dict(count=len(rows),max_gap_bb=max(r['solver_gap_bb'] for r in rows),
             max_reference_gap_bb=max(r['reference_gap_bb'] for r in rows),
             max_lp_value_error_bb=max(r['lp_value_error_bb'] for r in rows))
    for name in ('model','light','old'):
        out[name]={k:mean(r[name][k] for r in rows) for k in ('mae_bb','loss_bb')}
    out['passes']=out['max_gap_bb']<=.01 and out['max_reference_gap_bb']<=.01 and out['model']['mae_bb']<=.5 and out['model']['loss_bb']<=.1
    return out

if __name__=='__main__':
    split=sys.argv[1]
    allcases=list(cases())
    selected=[s for s in allcases if s['split']==split]
    data=json.loads(Path('poker_ai_pro_reports/ref54_'+split+'.json').read_bytes())
    check=sha256(json.dumps(selected,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    assert check==data['input_sha256']
    assert (json.loads(FILE.read_bytes())['training_sha256']==check)==(split=='dev')
    assert len(data['records'])==len(selected)
    with ProcessPoolExecutor(max_workers=5) as pool:
        rows=list(pool.map(compare,zip(selected,data['records'])))
    result=dict(overall=summary(rows),by_street={s:summary([r for r in rows if r['street']==s])
                for s in ('flop','turn','river')},records=rows)
    print(result['overall'])
    Path('poker_ai_pro_reports/score54_'+split+'.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
