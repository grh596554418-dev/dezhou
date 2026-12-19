from raise6 import limit,settle,prepare,plans,old,sha,root
import json,numpy as np
from pathlib import Path
def settle(paid,live,scores,detail=False):
    m,n=paid.shape
    gross=(27+6*n)+paid.sum(1);fee=np.minimum(18,gross*.03)
    val=-paid.astype(float);prev=np.zeros(m,int)
    layers=[];v=np.sort(paid,axis=1)
    for j in range(n):
        upper=v[:,j]
        pool=(upper-prev)*(n-j)+((27+6*n) if j==0 else 0)
        prev=upper
        if not pool.any():continue
        eligible=live&(paid>=upper[:,None])
        z=np.where(eligible,scores,-1)
        win=eligible&(z==z.max(1,keepdims=True))
        count=win.sum(1)
        assert not np.any((pool>0)&(count==0))
        val+=win*(pool*(1-fee/gross)/np.maximum(1,count))[:,None]
        if detail:layers.append((pool,eligible))
    assert np.allclose(val.sum(1)+fee,(27+6*n))
    return val,layers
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
                price=delta/((27+6*n)+paid.sum(1)+commit.sum(1)+delta)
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
    return val,tot,logs,layers,live,paid

out=root.parent/'phase55'
out.mkdir(exist_ok=True)
prev=root.parent/'phase6_position'
def read(p):return json.loads(p.read_bytes())
def start(n):
    p=read(prev/f'lock{n}.json')['policy']
    if n in [5,8]:
        f=prev/f'extra_lock{n}.json';k=read(f)
        assert k['accept'] and sha(f)==read(prev/f'extra{n}.json')['lock']
        p[0]=k['candidates'][k['selected']]
    return p
def payment(last):
    if last is None:return None
    assert 1<=last<=9
    v=np.full(9,36.);v[last-1]=-288
    return v
def utility(live,scores,missing,trigger,weight):
    if missing is None or trigger is None or weight is None:return None
    assert trigger in ('solo','none','showdown')
    assert len(set(missing))==len(missing)>=2 and set(missing)<=set(range(1,10))
    z=np.where(live,scores,-1)
    solo=(z==z.max(1,keepdims=True))&((z==z.max(1,keepdims=True)).sum(1,keepdims=True)==1)
    if trigger=='showdown':solo&=live.sum(1,keepdims=True)>1
    if trigger=='none':solo[:]=False
    eligible=np.zeros((len(z),9),bool);eligible[:,np.array(missing)-1]=True
    award=eligible[:,:z.shape[1]]&solo
    eligible[:,:z.shape[1]]&=~award
    assert min(weight)>0
    prob=eligible*weight;prob/=prob.sum(1,keepdims=True)
    v=36-324*prob
    assert np.allclose(v.sum(1),0)
    return v,prob,award
def utility_for(run,S,sc):
    return utility(run[4],S,*sc)
def params(p):
    return [p,[.29,.27,.65,1,1,.15],[.39,.34,.76,1,2,.08],[.69,.44,.91,0,1,.0],[.52,.18,.80,1,1,.18]]
def optimize(X,S,base,sc):
    p=base.copy();track=[]
    for seat in range(len(p)):
        rows=[]
        for q in params(base[seat]):
            r=sim(X,S,p[:seat]+[q]+p[seat+1:])
            v=r[0][:,seat]
            if sc:v=v+utility_for(r,S,sc)[0][:,seat]
            rows.append(v)
        i=int(np.argmax(np.mean(rows,axis=1)))
        d=rows[i]-rows[0]
        if d.mean()<=d.std(ddof=1)/len(d)**.5:i=0
        p[seat]=params(base[seat])[i]
        track.append(dict(chosen=i,means=np.mean(rows,axis=1).tolist()))
    return p,track
def evaluate(r,S,sc):
    v,pr,award=utility_for(r,S,sc)
    n=S.shape[1]
    return dict(chips=r[0].mean(0).tolist(),squid=v.mean(0).tolist(),sum=(r[0]+v[:,:n]).mean(0).tolist(),payer=pr.mean(0).tolist(),award=award.mean(0).tolist(),counts=r[1].tolist())
def compare(a,b,S,sc):
    n=S.shape[1]
    va=utility_for(a,S,sc)[0][:,:n];vb=utility_for(b,S,sc)[0][:,:n]
    x=b[0]-a[0];y=vb-va
    changes=np.zeros((len(S),n),bool)
    def paths(r):
        d={}
        for z in r[2]:
            if len(z)!=10:continue
            t,s,mask,due,final,fold,up,checked,inc,can=z
            d.setdefault((t,s),np.zeros(len(S),np.int64))
            d[t,s]=d[t,s]*512+np.where(mask,np.where(fold,1,2+final),0)
        return d
    def actions(r):
        d={}
        for z in r[2]:
            if len(z)==10:
                t,s,mask,_,final,fold=z[:6]
                prev=d.get((t,s),np.zeros(len(S),np.int64))
                d[t,s]=np.where(mask,prev*512+np.where(fold,1,2+final),prev)
        return d
    u,w=actions(a),actions(b)
    for key in set(u)|set(w):changes[:,key[1]]|=u.get(key,0)!=w.get(key,0)
    return dict(chips=x.mean(0).tolist(),squid=y.mean(0).tolist(),total=(x+y).mean(0).tolist(),se=((x+y).std(0,ddof=1)/len(S)**.5).tolist(),changed=changes.sum(0).tolist())
ones=[1.]*9
def case(n):
    scenarios={'hero_missing':([1,2],'solo',ones),'hero_marked':([2,3],'solo',ones),'swap':([1,3],'solo',ones),'three_left':([1,2,3,4],'solo',ones),'all_missing':(list(range(1,10)),'solo',ones)}
    X,S,_=prepare(n,768,55100+n)
    base=start(n)
    chip,log=optimize(X,S,base,None)
    fitted={k:optimize(X,S,base,sc) for k,sc in scenarios.items()}
    lock=out/f'lock{n}.json'
    lock.write_text(json.dumps(dict(base=base,chip=chip,chip_fit=log,scenarios=scenarios,policies=fitted)),encoding='utf8')
    runs=[]
    for seed in [55200+n,55300+n]:
        X,S,_=prepare(n,1024,seed)
        a=sim(X,S,chip,detail=True)
        rows={}
        for key,sc in scenarios.items():
            p=fitted[key][0];b=sim(X,S,p,detail=True)
            q=dict(baseline=evaluate(a,S,sc),adapted=evaluate(b,S,sc),paired=compare(a,b,S,sc))
            q['sensitivity']={}
            for name,trigger,weights in [('none','none',ones),('showdown','showdown',ones),('half','solo',[.5]+ones[1:]),('double','solo',[2]+ones[1:])]:
                q['sensitivity'][name]=compare(a,b,S,(sc[0],trigger,weights))
            rows[key]=q
        runs.append(dict(seed=seed,rows=rows))
    (out/f'{n}.json').write_text(json.dumps(dict(source=sha(__file__),lock=sha(lock),runs=runs),allow_nan=False),'utf8')
    print(n,[k for k in scenarios if fitted[k][0]!=chip],flush=True)
if __name__=='__main__':
    for n in (9,5,8):case(n)

