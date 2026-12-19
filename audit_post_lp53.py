"""Independent HiGHS LP. Re-enumerate legal boards with scalar v50 ranker."""
from itertools import combinations
from pathlib import Path
import json,sys
import numpy as np
from scipy.optimize import linprog
from poker_ai_pro.post_ref53 import library
from poker_ai_pro.g54.poker_math.cards import DECK,best_rank
from poker_ai_pro.post_baseline53 import features
from poker_ai_pro.post_hu53 import restricted

def audit(spot, *, check_legacy=True):
    hero,villain,board=spot['hero'],spot['villain'],tuple(spot['board'])
    p=spot['pot_bb']
    sizes=spot['bets_bb']
    m,n,k=len(hero),len(villain),len(sizes)+1
    win=np.zeros((m,n))
    valid=np.zeros((m,n))
    for i,h in enumerate(hero):
        for j,v in enumerate(villain):
            cards=set(h+v+list(board))
            if len(cards)!=len(board)+4:
                continue
            valid[i,j]=1
            total=pay=0
            for extra in combinations([c for c in DECK if c not in cards],5-len(board)):
                left=best_rank(board+extra+tuple(h))
                right=best_rank(board+extra+tuple(v))
                pay+=int(left>right)+.5*(left==right)
                total+=1
            win[i,j]=pay/total
    joint=valid/valid.sum()
    # Dual LP. Villain minimizes the weighted best response available to each hand.
    rows=[]
    rhs=[]
    for i in range(m):
        row=np.zeros(m+(k-1)*n)
        row[i]=-1
        rows.append(row)
        rhs.append(-p*(win[i]@joint[i]))
        for a,b in enumerate(sizes):
            row=np.zeros_like(row)
            row[i]=-1
            row[m+a*n:m+(a+1)*n]=joint[i]*((p+2*b)*win[i]-b-p)
            rows.append(row)
            rhs.append(-p*joint[i].sum())
    opt=linprog([1]*m+[0]*((k-1)*n),A_ub=rows,b_ub=rhs,
                bounds=[(None,None)]*m+[(0,1)]*((k-1)*n),method='highs')
    assert opt.success
    x=np.array(spot['hero_policy'])
    y=np.array(spot['call_policy'])
    prior=joint.sum(axis=1)
    def ev(calls):
        columns=[(joint*win).sum(axis=1)*p]
        for a,b in enumerate(sizes):
            columns.append(prior*p+(joint*((p+2*b)*win-b-p))@calls[:,a])
        return np.column_stack(columns)
    solved=ev(y)
    lower=(x[:,0]*solved[:,0]).sum()
    for a,b in enumerate(sizes,1):
        reached=x[:,a,None]*joint
        lower+=np.minimum((reached*((p+2*b)*win-b)).sum(axis=0),reached.sum(axis=0)*p).sum()
    upper=solved.max(axis=1).sum()
    assert lower-1e-7<=opt.fun<=upper+1e-7 and upper-lower<=.01
    assert np.max(np.abs(solved/prior[:,None]-spot['hero_action_ev_bb']))<1.e-7
    # Same tree, restricted fallback response (no raises, first to act).
    calls=np.array([[np.clip(.52+2.35*(features(board,tuple(v))-b/(p+2*b)-.14),.01,1)
                     for b in sizes] for v in villain])
    approx=ev(calls)
    if not check_legacy:
        return dict(lp_bb=opt.fun,gap_bb=upper-lower,reference_error_bb=abs(opt.fun-spot['value_bb']),
                    fallback_response_ev_mae_bb=float(abs(approx-solved).sum()/k),
                    fallback_response_best_reply_cost_bb=float(upper-solved[np.arange(m),approx.argmax(axis=1)].sum()))
    engine=restricted(board,hero,villain,p,sizes,spot['effective_bb'])
    assert engine['gap_bb']<=.01 and abs(engine['value_bb']-opt.fun)<=.01
    return dict(lp_bb=opt.fun,gap_bb=upper-lower,reference_error_bb=abs(opt.fun-spot['value_bb']),
                restricted_tree_value_error_bb=abs(opt.fun-engine['value_bb']),restricted_gap_bb=engine['gap_bb'],
                fallback_response_ev_mae_bb=float(abs(approx-solved).sum()/k),
                fallback_response_best_reply_cost_bb=float(upper-solved[np.arange(m),approx.argmax(axis=1)].sum()))
if __name__=='__main__':
    data={s['id']:audit(s) for s in library()}
    Path(sys.argv[1]).write_text(json.dumps(data,indent=2),encoding='utf8')
    print(len(data),{k:max(r[k] for r in data.values()) for k in next(iter(data.values()))})
