from raise6 import limit,settle,prepare,plans,old,sha,root
import json,numpy as np
from pathlib import Path
out=root.parent/'phase6_position'
out.mkdir(exist_ok=True)
def sim(X,scores,policy,stacks=None,detail=False,ablate=False):
    x,dry=X
    _,m,n=x.shape
    funds=np.broadcast_to(np.array([174]*n if stacks is None else stacks),(m,n))
    live=np.ones((m,n),bool);paid=np.zeros((m,n),int);P=policy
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
                skill=x[t,:,s];o,c,r,trap,mult=P[s][:5];credit=P[s][5] if len(P[s])>5 else .06
                call=np.minimum(high,cap);delta=call-commit[:,s]
                price=delta/(9*n+paid.sum(1)+commit.sum(1)+delta)
                checked=(acted[:,s]==0)&(due>0)&mask
                opening=(due==0)&(skill>=o)&~(dry[t,:,s]&(skill>=.67-.10*trap)&(pending.sum(1)>0))
                defend=(due>0)&(skill>=c+.55*price+.02*raises-credit*checked)
                aggressive=(due>0)&(skill>=r+.18*price+.04*raises)
                large=skill>.8
                if trap<0:
                    # wide policy extended to re-opened pots: same call rule, no raise
                    a,b=old.plans[int(-trap-1)]
                    opening=(due==0)&(skill+a>=.54)
                    large=skill+a>=.79
                    callers=np.maximum(0,(commit==high[:,None]).sum(1)-1)
                    defend=(due>0)&(skill+b>=.31+.38*price+.025*callers+.014*pending.sum(1))
                    aggressive=False
                up=mask&can&(raises<3)&(opening|aggressive)
                fold=mask&(due>0)&~defend&~up
                if ablate and s==0:up&=~checked;fold|=checked
                target=np.minimum(maximum,np.maximum(minimum,np.where(high==0,unit*(1+large),high+inc*int(mult))))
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
import itertools
from position6 import summary,sim as reference
def run(n):
    old=json.loads((out/f'lock{n}.json').read_bytes())['policy']
    pool=[[o,c,r,1,1,d] for o,c,r,d in itertools.product([.30,.38,.46,.54],[.25,.36],[.67,.83],[-.02,.08,.18])]
    def batch(seed,N):
        X,S,_=prepare(n,N,seed+n)
        val,t,*_=sim(X,S,old,detail=True)
        np.testing.assert_allclose(val,reference(X,S,old)[0])
        def compare(p):
            u,c,*_=sim(X,S,[p]+old[1:],detail=True)
            return dict(delta=summary(u[:,0]-val[:,0]),old=float(val[:,0].mean()),new=float(u[:,0].mean()),before=t[0].tolist(),after=c[0].tolist())
        return compare
    fit=batch(8100,2048)
    gains=[fit(p)['delta'] for p in pool]
    idx=int(np.argmax([v[0] for v in gains]))
    sel=batch(8200,4096)(pool[idx])
    d,e=sel['delta'];ok=d>1.645*e and gains[idx][0]>0
    path=out/f'extra_lock{n}.json'
    path.write_text(json.dumps(dict(seeds=[8100+n,8200+n,8300+n],train=gains,candidates=pool,selected=idx,selection=sel,accept=bool(ok),source=sha(__file__)),allow_nan=False),'utf8')
    test=batch(8300,4096)
    trial=test(pool[idx])
    final=trial if ok else test(old[0])
    (out/f'extra{n}.json').write_text(json.dumps(dict(lock=sha(path),candidate=trial,final=final)),'utf8')
    print(n,pool[idx],sel['delta'],ok,trial['delta'],final['after'],flush=True)
if __name__=='__main__':
    for n in [5,8]:run(n)

