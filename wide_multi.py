from wide_features import *
from study51 import deal,sha
import sys
# pairs of bet / call offsets; the complete plan is chosen before dealing.
plans=np.array([[0,0],[-.13,-.10],[.10,.10],[.1,-.1],[-.1,.10]])
def simulate(x,scores,policy,trace=False):
    _,M,n=x.shape
    i=np.arange(M);seat=np.arange(n)
    bias=plans[policy]
    live=np.ones((M,n),bool);paid=np.zeros((M,n),int);stats=[]
    for t,unit in enumerate([12,18,24]):
        possible=live.sum(1)>1
        willing=decision(x[t],bias[:,0])*live*possible[:,None]
        first=(willing>0).argmax(1);bet=willing[i,first]*unit
        opening=bet>0
        before=live.copy()
        callers=np.zeros(M,int)
        paid[i,first]+=bet
        calls=np.zeros_like(live);faced=np.zeros_like(live)
        pot=n*9+paid.sum(1)
        pending=before.sum(1)-1
        for step in range(1,n):
            s=(first+step)%n
            face=live[i,s]&opening
            pending-=face
            price=bet/(pot+bet)
            bar=.31+.38*price+.025*callers+.014*pending
            call=face & (x[t,i,s]+bias[s,1]>=bar)
            live[i,s]&=~face|call
            calls[i,s]=call;faced[i,s]=face
            callers+=call;paid[i,s]+=call*bet;pot+=call*bet
        refund=np.where(callers==0,bet,0)
        paid[i,first]-=refund
        if trace:
            assert np.array_equal(faced.sum(1),opening*(before.sum(1)-1))
            assert np.all(live<=before) and np.all(live.sum(1)>=1)
            assert np.all(paid<=174)
            stats.append(dict(open=before&possible[:,None]&((seat<=first[:,None])|~opening[:,None]),
                bettor=(seat==first[:,None])&opening[:,None],faced=faced,call=calls,fold=faced&~calls,
                amount=bet,paid=paid.copy(),live=live.copy(),refund=refund,order=first))
    gross=9*n+paid.sum(1);fee=np.minimum(.03*gross,18)
    rank=np.where(live,scores,-1)
    won=rank==rank.max(1,keepdims=True)
    val=won*((gross-fee)/won.sum(1))[:,None]-paid
    assert np.allclose(val.sum(1)+fee,9*n)
    return val,stats
def optimize(x,scores):
    n=x.shape[-1];pol=np.zeros(n,int)
    for _ in range(2):
        for s in range(n):
            def benefit(j):
                y=pol.copy();y[s]=j
                return simulate(x,scores,y)[0][:,s].mean()
            pol[s]=max(range(len(plans)),key=benefit)
    return pol
def evaluate(x,scores,pol):
    u,stats=simulate(x,scores,pol,True)
    gaps=[];errors=[];alts=[]
    for s in range(len(pol)):
        diff=[]
        for j in range(len(plans)):
            z=pol.copy();z[s]=j
            diff.append(simulate(x,scores,z)[0][:,s]-u[:,s])
        gain=np.mean(diff,1)
        gaps.append(gain.max());errors.append(np.std(diff[gain.argmax()],ddof=1)/len(u)**.5)
        alts.append(gain.tolist())
    counts=[{k:d[k].sum(0).tolist() for k in ['open','bettor','faced','call','fold']} for d in stats]
    return dict(gain=gaps,se=errors,alternatives=alts,ev=u.mean(0).tolist(),counts=counts),u,stats
def run(n,N=2048):
    result={'n':n,'seeds':[],'samples':N}
    for j in range(3):
        seed=55000+100*j+n
        rows,scores,cov=deal(n,N,seed)
        fine,coarse,ref,sparse=features(rows,None if not j else ref)
        if not j:
            pol=optimize(fine,scores)
            result['policy']=pol.tolist()
        a,u,trace=evaluate(fine,scores,pol)
        c,v,control=evaluate(coarse,scores,pol)
        changes=[]
        for t,(x,y) in enumerate(zip(trace,control)):
            face=x['faced']&y['faced']&(x['amount']==y['amount'])[:,None]&(x['order']==y['order'])[:,None]
            changes.append(dict(shared_face=int(face.sum()),changed_call=int(np.sum(face&(x['call']!=y['call']))),
                changed_bettor_or_size=int(np.sum((x['amount']!=y['amount'])|((x['amount']>0)&(x['order']!=y['order']))))))
        result['seeds'].append(dict(seed=seed,coverage=[[s['classes'],s['physical']] for s in cov['seats']],fine=a,control=c,
           rare_per_street=sparse.sum((1,2)).tolist(),changes=changes,paired_change=(u-v).mean(0).tolist(),paired_se=((u-v).std(0,ddof=1)/N**.5).tolist()))
        if j==1:
            ix=int(np.argmax(sum(z['fold'].sum(1)+z['call'].sum(1) for z in trace)))
            result['example']=dict(deal=rows[ix],streets=[{k:v[ix].tolist() for k,v in z.items()} for z in trace],ev=u[ix].tolist())
    savefile(str(n)+'.json',result)
    print(n,max(result['seeds'][1]['fine']['gain']),flush=True)
if __name__=='__main__':
    examples()
    savefile('source.json',dict(plans=plans.tolist(),sha={p:sha(p) for p in ['wide_features.py','wide_multi.py','study51.py','research47.py']},python=sys.version,numpy=np.__version__))
    for n in range(3,10):run(n)

