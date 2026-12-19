"""Offline 3-9 seat limited raise study, no panel imports or live calls."""
import json,sys
from pathlib import Path
import numpy as np
from study51 import deal,sha
from wide_features import features
import wide_multi as old
root=Path('poker_ai_pro_reports/phase5_raise')
# open, call, raise thresholds; trap on dry boards; preferred raise multiplier
plans=np.array([[o,c,r,t,m] for o,t in [(.46,0),(.61,1),(.74,1)] for c in [.24,.39] for r,m in [(.69,1),(.87,2)]]+
 [[.32,.14,.53,0,2],[.86,.28,.58,1,1],[.36,.49,.95,0,1],[.54,.20,1.1,0,1],[.95,.22,.44,1,2],[.25,.20,.88,0,1]])
def limit(high,inc,acted,cap,other):
    # cumulative short raises reopen only after a full increment
    low=high+inc
    can=(other>high)&(cap>high)&((acted<0)|(high-acted>=inc))
    max_to=np.minimum(cap,other)
    minimum=np.minimum(low,cap)
    return can&(minimum<=max_to),minimum,max_to
def settle(paid,live,scores,detail=False):
    m,n=paid.shape
    gross=9*n+paid.sum(1);fee=np.minimum(18,gross*.03)
    val=-paid.astype(float);prev=np.zeros(m,int)
    layers=[];v=np.sort(paid,axis=1)
    for j in range(n):
        upper=v[:,j]
        pool=(upper-prev)*(n-j)+(9*n if j==0 else 0)
        prev=upper
        if not pool.any():continue
        eligible=live&(paid>=upper[:,None])
        z=np.where(eligible,scores,-1)
        win=eligible&(z==z.max(1,keepdims=True))
        count=win.sum(1)
        assert not np.any((pool>0)&(count==0))
        val+=win*(pool*(1-fee/gross)/np.maximum(1,count))[:,None]
        if detail:layers.append((pool,eligible))
    assert np.allclose(val.sum(1)+fee,9*n)
    return val,layers
def sim(X,scores,policy,stacks=None,detail=False,ablate=False):
    x,dry=X
    _,m,n=x.shape
    funds=np.broadcast_to(np.array([174]*n if stacks is None else stacks),(m,n))
    live=np.ones((m,n),bool);paid=np.zeros((m,n),int);P=plans[policy]
    logs=[];tot=np.zeros((n,7),int)
    for t,unit in enumerate([12,18,24]):
        remain=funds-paid
        commit=np.zeros_like(paid);acted=np.full_like(paid,-1)
        pending=live&(remain>0);pending[pending.sum(1)<2]=False
        high=np.zeros(m,int);inc=high+6;raises=high.copy()
        for cycle in range(5):
            if not pending.any():break
            for s in range(n):
                if not pending[:,s].any():continue
                due=high-commit[:,s]
                other=np.where(live,remain,0);other[:,s]=0;other=other.max(1)
                mask=pending[:,s]&((other>high)|(due>0))
                pending[:,s]=False
                if not mask.any():continue
                cap=remain[:,s];can,minimum,maximum=limit(high,inc,acted[:,s],cap,other)
                skill=x[t,:,s];o,c,r,trap,mult=P[s]
                call=np.minimum(high,cap);delta=call-commit[:,s]
                price=delta/(9*n+paid.sum(1)+commit.sum(1)+delta)
                checked=(acted[:,s]==0)&(due>0)&mask
                opening=(due==0)&(skill>=o)&~(dry[t,:,s]&(skill>=.67-.10*trap)&(pending.sum(1)>0))
                defend=(due>0)&(skill>=c+.55*price+.02*raises-.06*checked)
                aggressive=(due>0)&(skill>=r+.18*price+.04*raises)
                up=mask&can&(raises<3)&(opening|aggressive)
                fold=mask&(due>0)&~defend&~up
                if ablate and s==0:up&=~checked;fold|=checked
                target=np.minimum(maximum,np.maximum(minimum,np.where(high==0,unit*(1+(skill>.8)),high+inc*int(mult))))
                final=np.where(up,target,call)
                final=np.where(mask&~fold,final,commit[:,s])
                change=final-high
                assert not np.any(up&((change<=0)|((change<inc)&(final!=cap))))
                if detail:
                    checkback=checked
                    tot[s]+=np.array([mask.sum(),checked.sum(),(checked&fold).sum(),(checked&~up&~fold).sum(),(checked&up).sum(),(up&(raises==1)).sum(),(up&(raises==2)).sum()])
                    logs.append((t,s,mask.copy(),due,final.copy(),fold,up,checked,inc.copy(),can.copy()))
                live[:,s]&=~fold
                commit[:,s]=final
                inc=np.maximum(inc,change)
                high=np.maximum(high,final)
                raises+=up
                acted[mask,s]=high[mask]
                if up.any():pending|=up[:,None]&live&(commit<high[:,None])&(commit<remain)
                pending[live.sum(1)<2]=False
        assert not pending.any()
        high2=np.partition(commit,-2,axis=1)[:,-2]
        paid+=np.minimum(commit,high2[:,None])
        if detail:logs.append((t,high-high2,paid.copy(),live.copy()))
        assert np.all(paid<=funds)
    val,layers=settle(paid,live,scores,detail)
    return val,tot,logs,layers
def prepare(n,N,seed):
    rows,scores,cov=deal(n,N,seed)
    x=features(rows)[0]
    dry=np.zeros_like(x,bool)
    for j,(_,b) in enumerate(rows):
        for t in range(3):
            d=b[:3+t]
            dry[t,j]=max(sum(c[1]==s for c in d) for s in 'cdhs')<3 and len(set(c[0] for c in d))==len(d)
    return (x,dry),scores,rows
def trials(X,S,pol,s,options):
    return np.array([sim(X,S,pol[:s]+[j]+pol[s+1:])[0][:,s] for j in range(options)])
def trace(log,layers,i):
    history=[]
    for z in log:
        if len(z)==4:
            t,ref,p,l=z;history.append([t,'close',int(ref[i]),p[i].tolist(),l[i].tolist()])
        elif z[2][i]:
            t,s,_,due,f,fold,up,ch,inc,can=z
            history.append([t,s+1,'fold' if fold[i] else ('raise' if due[i] else 'bet') if up[i] else 'call' if due[i] else 'check',int(f[i]),int(inc[i]),bool(can[i])])
    return dict(actions=history,layers=[[int(p[i]),(np.where(e[i])[0]+1).tolist()] for p,e in layers if p[i]])
def run(n):
    X,S,_=prepare(n,640,6100+n)
    pol=[3]*n
    for s in range(n):pol[s]=int(trials(X,S,pol,s,12).mean(1).argmax())
    prior=json.loads((old.out/f'{n}.json').read_bytes())['policy']
    result=dict(policy=pol,legacy=prior,runs=[])
    for seed in (6400+n,6500+n):
        X,S,rows=prepare(n,1024,seed)
        val,tot,log,layers=sim(X,S,pol,detail=True)
        legacy=old.simulate(X[0],S,np.array(prior))[0]
        ctrl=sim(X,S,pol,ablate=True)[0]
        gains=[]
        for s in range(n):
            g=trials(X,S,pol,s,len(plans))-val[:,s]
            gains.append(g.mean(1).tolist())
        picks=set()
        for z in log:
            if len(z)==10 and z[1]==0:
                for flag in (z[5],z[6],~z[5]&~z[6]):
                    ids=np.flatnonzero(z[7]&flag)
                    if len(ids):picks.add(int(ids[0]))
        def paired(v):
            d=val[:,0]-v[:,0]
            return [d.mean(),d.std(ddof=1)/len(d)**.5]
        result['runs'].append(dict(seed=seed,counts=tot.tolist(),ev=val.mean(0).tolist(),delta_legacy=paired(legacy),delta_force_fold=paired(ctrl),gains=gains,examples=[dict(id=i,deal=rows[i],**trace(log,layers,i)) for i in sorted(picks)]))
    root.mkdir(parents=True,exist_ok=True)
    (root/f'{n}.json').write_text(json.dumps(result,allow_nan=False),'utf8')
    print(n,pol,np.sum([a['counts'][0] for a in result['runs']],0),flush=True)
if __name__=='__main__':
    for n in range(3,10):run(n)

