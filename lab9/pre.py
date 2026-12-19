"""Offline nine-seat conditional preflop experiment. All amounts in BB."""
import itertools, random
import numpy as np
from common9 import save
from poker_ai_pro.g54.poker_math.hand_masks import DECK, mask_showdown

SEATS = 'UTG UTG1 UTG2 LJ HJ CO BTN SB BB'.split()
DEPTHS = [20,40,60,100,150,200,300,400]
SIZES = [2,2.5,3,4,5,6,8,10,15,20]
PAIRS = list(itertools.combinations(DECK,2))
R = '23456789TJQKA'

def describe(pair):
    a,b = sorted([R.index(x[0]) for x in pair],reverse=True)
    same = pair[0][1]==pair[1][1]
    label = R[a]+R[b]+('' if a==b else 's' if same else 'o')
    return label, (50+5*a if a==b else 3*a+3*b+8*same+4*(a-b<=2)+6*(a==12))

LABEL,POWER = zip(*(describe(x) for x in PAIRS))
def deal(seed):
    rng=random.Random(seed)
    scores=[]; ranks=[]
    for pair in PAIRS:
        d=rng.sample([x for x in DECK if x not in pair],21)
        hands=[pair]+[d[i:i+2] for i in range(0,16,2)]
        scores.append([describe(h)[1] for h in hands])
        values=mask_showdown(d[-5:],dict(enumerate(hands)))
        ordered=sorted(values.values())
        ranks.append([ordered.index(v) for v in values.values()])
    return np.searchsorted(sorted(POWER),scores,side='right')/1326,np.array(ranks)

def settle(w,live,rank):
    # Refund the unmatched high wager before applying a proportional rake.
    w=np.minimum(w,np.partition(w,7)[:,7,None])
    gross=w.sum(1)+4.5
    rake=np.where(live.sum(1)>1,np.minimum(3,.03*gross),0)
    winners=live & (rank==np.where(live,rank,-1).max(1)[:,None])
    share=winners/winners.sum(1)[:,None]*gross[:,None]
    side=np.where(np.where(live,w,np.inf).min(1)<w.max(1))[0]
    for i in side:
        previous=0
        share[i]=0
        for level in sorted(set(w[i])-{0}):
            eligible=live[i] & (w[i]>=level)
            best=eligible & (rank[i]==rank[i,eligible].max())
            pot=(level-previous)*(w[i]>=level).sum()+(4.5 if previous==0 else 0)
            share[i]+=best*pot/best.sum()
            previous=level
    net=share*(1-rake/gross)[:,None]-w-.5
    assert np.max(abs(net.sum(1)+rake))<1e-8
    return net,len(side)

def play(hero,depth,cards,seed,mixed=False,response=None):
    cap=depth-.5
    actions=[1]+[x for x in SIZES if x<cap]+[cap]
    k=len(actions); n=1326*k
    idx=np.arange(n)
    power,rank=[np.tile(np.roll(a,hero,axis=1),(k,1)) for a in cards]
    stacks=np.full((n,9),cap)
    if mixed:
        for j,c in enumerate([6,12,18],1): stacks[:,(hero+j)%9]=c-.5
    live=np.ones((n,9),bool); live[:,:min(hero,7)]=False
    w=np.zeros((n,9)); w[:,7]=1 if hero==8 else .5; w[:,8]=1
    high=np.repeat(actions,1326)
    w[:,hero]=high
    last=np.maximum(1,high-1)
    acted=np.full((n,9),-999.)
    acted[:,hero]=high
    if hero==8: acted[:,7]=1
    pending=live.copy(); pending[:,hero]=False
    if hero==8: pending[:,7]=high>1
    bets=np.where(high>1,2,1)
    calls=np.zeros(n,int)
    stats=dict(squeeze=0,jam=int((high==cap).sum()),multi_call_ge10=0,short_raise=0)
    rng=np.random.default_rng(seed)
    for t in range(63):
        p=(hero+t+1)%9
        funded=live & (w<stacks)
        pending &= funded & (live.sum(1)>1)[:,None] & ((funded.sum(1)>1)[:,None] | (w<high[:,None]))
        if not pending.any():break
        i=idx[pending[:,p]]
        if not len(i):continue
        pending[i,p]=False
        h=high[i]; stack=stacks[i,p]; cost=np.minimum(stack,h)-w[i,p]
        price=cost/(w[i].sum(1)+4.5+cost)
        strength=power[i,p]
        threshold=.40+price*.72+.08*np.log2(h)+.04*(bets[i]-1)-.011*p
        u=rng.random(1326)[i%1326]
        keep=(cost==0)|(u<np.clip(.5+(strength-threshold)*3,.025,.99))
        if response is not None:
            # Respond only to the original raise. Price includes dead money.
            bucket=(strength*13260//1327+1e-9).astype(int).clip(0,9)
            eq=response[i//1326,bucket]
            # Approximate decline in equity after other callers enter.
            multi=eq**(1+.95*calls[i])
            defended=u<np.clip(.5+8*(multi-price/.97),.015,.995)
            keep=np.where(bets[i]==2,defended,keep)
        rights=(h-acted[i,p]>=last[i]) & (funded[i].sum(1)>1)
        raise_mask=keep & rights & (stack>h) & (bets[i]<5) & (u<np.clip((strength-.875)*4+.025*calls[i]-.045*(bets[i]-1),.008,.8))
        target=np.minimum(stack,np.maximum(h+last[i],h*(3+.6*calls[i])))
        target=np.where((bets[i]>=4)|(target>.56*stack),stack,target)
        j=i[raise_mask]
        inc=target[raise_mask]-high[j]
        assert np.all((inc>=last[j])|(target[raise_mask]==stacks[j,p]))
        stats['short_raise']+=int((inc<last[j]).sum())
        stats['squeeze']+=int(((bets[j]==2)&(calls[j]>0)).sum())
        stats['jam']+=int((target[raise_mask]==stacks[j,p]).sum())
        stats['multi_call_ge10']+=int(((h>=10)&(calls[i]==1)&keep&~raise_mask&(cost>0)).sum())
        calls[i]+=keep & ~raise_mask & (cost>0)
        calls[j]=0
        bets[j]+=1
        last[j]=np.maximum(last[j],inc)
        high[j]=target[raise_mask]
        live[i,p]=keep
        w[i,p]=np.where(keep,np.minimum(stack,high[i]),w[i,p])
        acted[i,p]=high[i]
        pending[j]=live[j] & (w[j]<high[j,None])
    else:raise RuntimeError('round failed to close')
    assert (w<=stacks).all() and not (live & (w<high[:,None]) & (w<stacks) & (live.sum(1)>1)[:,None]).any()
    net,stats['sidepots']=settle(w,live,rank)
    stats['bets']=np.bincount(bets,minlength=6).tolist()
    stats['players']=np.bincount(live.sum(1),minlength=10).tolist()
    a=['check' if hero==8 else 'limp',*actions[1:-1],'jam']
    ev=net[:,hero].reshape(k,1326)
    if hero!=8:
        a=['fold']+a
        ev=np.vstack((np.full(1326,-1 if hero==7 else -.5),ev))
    return a,ev,stats

def equity_matrix(training):
    count=np.zeros((10,10))
    wins=count.copy()
    for power,rank in training:
        b=np.floor(power*13260/1327+1e-9).astype(int)
        for i in range(1,9):
            key=b[:,i],b[:,0]
            np.add.at(count,key,1)
            np.add.at(wins,key,(rank[:,i]>rank[:,0])+.5*(rank[:,i]==rank[:,0]))
    return (wins+5)/(count+10)

def main():
    rows=[]; groups=np.searchsorted(sorted(POWER),POWER,side='right')*10//1327
    training={d:deal(12345+d) for d in DEPTHS}
    matrix=equity_matrix(training.values())
    base=[]
    for d in DEPTHS:
        deals=[training[d],deal(12345+d+500)]
        for p in range(9):
            a,x,s=play(p,d,deals[0],d*10+p)
            _,y,v=play(p,d,deals[1],5000+d*10+p)
            policy=[]; sample=np.zeros(1326)
            for g in sorted(set(groups)):
                z=groups==g
                train=x[:,z].mean(1)
                best=train.argmax()
                sample[z]=y[best,z]
                policy.append(dict(bucket=int(g),n=int(z.sum()),pick=a[best],train=train.round(5).tolist(),test=y[:,z].mean(1).round(5).tolist()))
            delta=y-sample
            rows.append(dict(depth=d,seat=SEATS[p],actions=a,train_routes=s,test_routes=v,policy=policy,
                test_EV=float(sample.mean()),fixed_deviation=delta.mean(1).tolist(),paired_SE=(delta.std(1,ddof=1)/np.sqrt(1326)).tolist()))
            base.append(rows.pop())
            prev=base[-1]
            # Conditional on original action, mix 50% baseline range and 50% random.
            first=int(p!=8)
            prior=np.bincount(groups,minlength=10)/1326
            ranges=[]
            for action in a[first:]:
                freq=np.array([g['n']*(g['pick']==action) for g in prev['policy']])
                ranges.append(.5*(prior+(freq/freq.sum() if freq.sum() else prior)))
            response=np.array(ranges)@matrix.T
            _,xp,sp=play(p,d,deals[0],d*10+p,response=response)
            _,yp,vp=play(p,d,deals[1],5000+d*10+p,response=response)
            policy=[]
            samples=np.zeros((2,1326))
            for g in sorted(set(groups)):
                z=groups==g
                train=np.minimum(x[:,z].mean(1),xp[:,z].mean(1))
                best=train.argmax()
                samples[0,z]=y[best,z]
                samples[1,z]=yp[best,z]
                policy.append(dict(bucket=int(g),n=int(z.sum()),pick=a[best],train=train.round(5).tolist(),
                    test=np.minimum(y[:,z].mean(1),yp[:,z].mean(1)).round(5).tolist(),
                    pressure_test=yp[:,z].mean(1).round(5).tolist()))
            scenario=int(samples.mean(1).argmin())
            delta=(y,yp)[scenario]-samples[scenario]
            rows.append(dict(depth=d,seat=SEATS[p],actions=a,train_routes=sp,test_routes=vp,policy=policy,
                test_EV=float(samples.mean(1).min()),test_by_environment=samples.mean(1).tolist(),
                base_under_pressure=float(np.mean([yp[a.index(prev['policy'][g]['pick']),i] for i,g in enumerate(groups)])),
                ranges=np.round(ranges,5).tolist(),deviation_environment=scenario,
                fixed_deviation=delta.mean(1).tolist(),paired_SE=(delta.std(1,ddof=1)/np.sqrt(1326)).tolist()))
        print('completed' ,d,flush=True)
    mixed=play(0,100,deals[1],869,True)[2]
    save('pre_base.json',dict(rows=base,mixed=mixed,buckets={label:int(g) for label,g in zip(LABEL,groups)},pairs=1326))
    save('pre.json',dict(rows=rows,eq=matrix.tolist(),mixed=mixed,buckets={label:int(g) for label,g in zip(LABEL,groups)},pairs=1326))
if __name__=='__main__':main()
