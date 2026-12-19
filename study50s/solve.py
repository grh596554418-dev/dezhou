"""Offline conditional research. Never used as a VERIFIED action source."""
import json, hashlib, random, itertools, time, sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
if not (ROOT/'poker_ai_pro').is_dir(): ROOT=Path('D:/项目/德州')
sys.path.insert(0,str(ROOT))
from poker_ai_pro.g54.poker_math.hand_masks import DECK,mask_showdown
from poker_ai_pro.g54.strategy.sqlite_lookup import digest,encode

def strength(hand):
    a,b=sorted('23456789TJQKA'.index(c[0]) for c in hand)
    return 50+5*a if a==b else 3*(a+b)+8*(hand[0][1]==hand[1][1])+4*(b-a<=2)+6*(b==12)
cuts=np.percentile([strength(h) for h in itertools.combinations(DECK,2)],[25,50,70,85,95,98])
K=len(cuts)+1

def deal(n,seed):
    rng=random.Random(seed)
    rank=[]; bucket=[]
    for j in range(n):
        cards=rng.sample(DECK,23)
        hands={s:cards[2*s:2*s+2] for s in range(9)}
        v=mask_showdown(cards[18:],hands)
        rank.append([sorted(v.values()).index(z) for z in v.values()])
        bucket.append([strength(h) for h in hands.values()])
    return np.array(rank,np.int8),np.searchsorted(cuts,bucket,side='right')

def payouts(w,live,rank,holders):
    # Chips including ante paid, refund unmatched excess. Independent side pots.
    w=np.minimum(w,np.partition(w,-2)[-2])
    gross=w.sum()+27
    rake=min(.03*gross,18) if live.sum()>1 else 0.
    money=np.zeros(rank.shape)
    last=0; first=None
    for level in sorted(set(w)-{0}):
        eligible=np.flatnonzero(live & (w>=level))
        assert len(eligible)
        scores=rank[:,eligible]
        winners=scores==scores.max(1,keepdims=True)
        frac=winners/winners.sum(1,keepdims=True)
        pot=(level-last)*(w>=level).sum()+(27 if last==0 else 0)
        money[:,eligible]+=pot*frac
        if last==0:
            first=np.zeros(rank.shape,bool)
            first[:,eligible]=frac==1
        last=level
    chips=money*(1-rake/gross)-w-3
    assert np.max(abs(chips.sum(1)+rake))<1e-7
    missing=~holders
    after=missing & ~first
    # Relative to current expected transfers. Only the sole main winner can gain a squid.
    fish=324*(missing/missing.sum()-after/after.sum(1,keepdims=True))
    assert np.max(abs(fish.sum(1)))<1e-7
    return chips,fish

def menu(d):
    a={x['action_type']:x for x in d['legal']}
    choices=[('fold',0),('call',a['CALL']['target_amount'])]
    jam=a['ALL_IN']['target_amount']
    assert jam==d['remaining_stacks'][0]+d['contributions'][0]
    if 'RAISE' in a:
        r=a['RAISE']
        for t in (r['min_amount'],max(r['min_amount'],choices[1][1]+d['pot'])):
            if t<jam and t<=r['max_amount'] and (t-r['min_amount'])%r['step']==0 and ('raise',t) not in choices:
                choices.append(('raise',t))
    return choices+[('jam',jam)]

def build(d,rank):
    w=np.array(d['contributions'])
    cap=w+np.array(d['remaining_stacks'])
    assert (cap+3==[d['starting_stacks'][str(i)] for i in range(1,10)]).all()
    assert d['pot']==w.sum()+27 and d['ante']==3 and d['blinds']==[3,6]
    alive=np.ones(9,bool)
    for a in d['actions']:
        if a['kind']=='fold': alive[a['seat']-1]=False
    holders=np.array([x=='present' for x in d['observed_squid']['ownership']])
    assert alive[0] and holders.sum()<8
    table=[]
    for kind,t in menu(d):
        initial=alive.copy()
        if kind=='fold':initial[0]=False
        price=max(t,max(w))
        seats=np.flatnonzero(initial & (w<price) & (w<cap) & (np.arange(9)>0))
        if kind=='fold':seats=seats[:0]
        paid=np.where(initial,np.minimum(cap,price),w)
        vals=np.empty((2**len(seats),len(rank),9),np.float32)
        bonus=np.empty_like(vals)
        for m in range(len(vals)):
            live=initial.copy()
            live[seats]=(m>>np.arange(len(seats)))&1
            vals[m],bonus[m]=payouts(np.where(live,paid,w),live,rank,holders)
        table.append((seats,vals,bonus))
    return table

def normalize(reg):
    a=np.maximum(reg,0)
    z=a.sum(-1,keepdims=True)
    return np.divide(a,z,out=np.full_like(a,1/a.shape[-1]),where=z>0)

def run(table,buckets,epochs,seed,scale=1,policy=None):
    # Each responding seat sees own bucket and hero size, not peers' responses.
    # Counterfactual action values use common private deals and common opponent draws.
    train=policy is None
    n=len(buckets); idx=np.arange(n)
    rng=np.random.default_rng(seed)
    H=np.zeros((K,len(table)))
    R=[np.zeros((len(s),K,2)) for s,_,_ in table]
    total=0.; mean=[0. for _ in R]
    best=[]; gains=[]; scores=[]
    for epoch in range(epochs):
        hero=normalize(H) if train else policy[0]
        reach=hero[buckets[:,0]]
        U=np.empty((n,len(table)))
        for j,(seats,chip,fish) in enumerate(table):
            p=normalize(R[j]) if train else policy[1][j]
            if train:mean[j]=mean[j]+(epoch+1)*p
            probs=p[np.arange(len(seats)),buckets[:,seats],1]
            m=((rng.random(probs.shape)<probs) @ (1<<np.arange(len(seats))))
            def val(mask,i):
                return chip[mask,idx,i]+scale*fish[mask,idx,i]
            U[:,j]=val(m,0)
            for k,i in enumerate(seats):
                delta=(val(m|(1<<k),i)-val(m&~(1<<k),i))*reach[:,j]
                diff=np.bincount(buckets[:,i],weights=delta,minlength=K)
                reg=np.column_stack((-p[k,:,1]*diff,p[k,:,0]*diff))
                if train:R[j][k]+=reg
                else:gains.append(reg.max(1).sum()/n)
        U-=U[:,0:1].copy()
        expected=(U*reach).sum(1)
        diff=U-expected[:,None]
        G=np.stack([np.bincount(buckets[:,0],weights=x,minlength=K) for x in diff.T],axis=1)
        if train:
            total=total+(epoch+1)*hero
            H+=G
        else:
            best.append(G.max(1).sum()/n)
            scores.append(expected.mean())
    if train:
        denom=epochs*(epochs+1)/2
        return total/denom,[x/denom for x in mean]
    return dict(mean_vs_fold=float(np.mean(scores)),hero_deviation=float(np.mean(best)),
                max_single_response_deviation=float(max(gains,default=0)))

def solve(item,train,test,epochs,seed):
    d=item['decision']
    assert digest(encode(d))==item['id'] and not item['formal'] and item['status']=='hypothesis_only'
    table=build(d,train[0])
    p=run(table,train[1],epochs,seed)
    base=run(table,train[1],epochs,seed,0)
    del table
    table=build(d,test[0])
    def evaluate(q,scale=1):return run(table,test[1],2,seed+1,scale,q)
    return dict(id=item['id'],menu=menu(d),hero_buckets=p[0].tolist(),
                response_buckets=[dict(seats=(s+1).tolist(),weights=x.tolist()) for (s,_,_),x in zip(table,p[1])],
                heldout=evaluate(p),chip_policy_with_squid=evaluate(base),
                chip_policy_no_squid=evaluate(base,0),
                mean_tv=float(np.abs(p[0]-base[0]).sum(1).mean()/2))

def main():
    file=ROOT/'poker_ai_pro_reports/requests49.json'
    data=json.loads(file.read_bytes())
    n,epochs,limit=map(int,sys.argv[1:4])
    train=deal(n,5041);test=deal(2*n,5042)
    out=Path(__file__).parent/'results'
    out.mkdir(exist_ok=True)
    config=dict(input_sha256=digest(file.read_bytes()),source_sha256=digest(Path(__file__).read_bytes()),
                deals=n,epochs=epochs,seeds=[5041,5042],cuts=cuts.tolist(),formal=False)
    start=time.time()
    for i,item in enumerate(data['requests'][:limit]):
        path=out/(item['id']+'.json')
        if path.exists() and json.loads(path.read_bytes())['config']==config:continue
        r=solve(item,train,test,epochs,50000+2*i)
        tmp=path.with_suffix('.tmp')
        tmp.write_bytes(encode(dict(config=config,result=r)))
        tmp.replace(path)
        if i%10==0:print(i,round(time.time()-start,1),flush=True)
if __name__=='__main__':main()
