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
                skill=x[t,:,s];o,c,r,trap,mult=P[s]
                call=np.minimum(high,cap);delta=call-commit[:,s]
                price=delta/(9*n+paid.sum(1)+commit.sum(1)+delta)
                checked=(acted[:,s]==0)&(due>0)&mask
                opening=(due==0)&(skill>=o)&~(dry[t,:,s]&(skill>=.67-.10*trap)&(pending.sum(1)>0))
                defend=(due>0)&(skill>=c+.55*price+.02*raises-.06*checked)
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
def summary(d):
    return [float(d.mean()),float(d.std(ddof=1)/np.sqrt(len(d)))]
def change(p,i,v):return p[:i]+[v]+p[i+1:]
def candidates(n,i):
    pos=i/(n-1);crowd=(n-3)/6
    return [[o+.05*crowd-.07*pos,c+.04*crowd-.03*pos,r+.04*crowd-.04*pos,t,m]
      for o,c,r,t,m in [(0.39,.26,.76,1,1),(.5,.31,.8,1,1),(.61,.34,.84,1,2),(.45,.37,.88,0,1),(.52,.23,.64,0,1),(.68,.30,.74,1,2),(.4,.19,.8,1,2),(.54,.34,.69,0,2)]]
def case(n):
    raw=json.loads((root/f'{n}.json').read_bytes())
    base=plans[raw['policy']].tolist()
    wide=[[0,0,0,-j-1,1] for j in raw['legacy']]
    def batch(seed,N):
        X,S,_=prepare(n,N,seed+n)
        return lambda p:sim(X,S,p,detail=False)[0],X,S
    # Same opponents for every candidate. Select one on fit; independent gate before holdout.
    fit,_,_=batch(7100,768);select,_,_=batch(7200,1536)
    orig=fit(base);ref=select(base)
    frozen=[];track=[]
    for i in range(n):
        options=candidates(n,i)
        gains=[summary(fit(change(base,i,q))[:,i]-orig[:,i]) for q in options]
        j=max(range(len(options)),key=lambda j:gains[j][0])
        g,e=summary(select(change(base,i,options[j]))[:,i]-ref[:,i])
        ok=g>1.645*e and gains[j][0]>0
        frozen.append(options[j] if ok else base[i])
        track.append(dict(train=gains,idx=j,select=[g,e],accepted=bool(ok)))
    path=out/f'lock{n}.json'
    path.write_text(json.dumps(dict(base=base,policy=frozen,selection=track)),encoding='utf8')
    f,X,S=batch(7300,3072)
    A,ta,*_=sim(X,S,base,detail=True);B,tb,*_=sim(X,S,frozen,detail=True)
    V=f(wide);W=old.simulate(X[0],S,np.array(raw['legacy']))[0]
    np.testing.assert_allclose(A, __import__('raise6').sim(X,S,raw['policy'])[0])
    np.testing.assert_allclose(V,W,atol=1e-8)
    indiv=[]
    for i in range(n):
        alone=f(change(base,i,frozen[i]))[:,i] if track[i]['accepted'] else A[:,i]
        direct=summary(A[:,i]-f(change(base,i,wide[i]))[:,i])
        before=summary(f(change(wide,i,base[i]))[:,i]-V[:,i])
        stress=[summary(f(change(frozen,i,q))[:,i]-B[:,i]) for q in [base[i],wide[i],plans[12],plans[16],plans[17]]]
        indiv.append(dict(raise_vs_wide_with_raise_others=direct,raise_vs_wide_with_wide_others=before,
           single=summary(alone-A[:,i]),joint=summary(B[:,i]-A[:,i]),stress=stress))
    d=dict(n=n,lock=sha(path),prior=sha(root/f'{n}.json'),code=sha(__file__),seeds=[7100+n,7200+n,7300+n],
       seats=indiv,base_counts=ta.tolist(),new_counts=tb.tolist(),base_vs_legacy=summary(A[:,0]-W[:,0]),
       legacy_all=summary(W[:,0]),base_all=summary(A[:,0]),new_all=summary(B[:,0]))
    (out/f'{n}.json').write_text(json.dumps(d),'utf8')
    print(n,[i+1 for i,q in enumerate(track) if q['accepted']],indiv[0]['single'],tb[0,1:5],flush=True)
if __name__=='__main__':
    for n in [6,5,8,3,4,7,9]:case(n)

