"""5.1/2: independent weighted ranges conditioned on physical compatibility."""
import random,hashlib,json,sys,math
from pathlib import Path
from collections import Counter
from hidden410 import np,learn,evaluate
from research47 import score,classes,groups
from poker_ai_pro.g54.poker_math.cards import DECK,validate_cards
from poker_ai_pro.g54.poker_math.hand_masks import mask_rank
from poker_ai_pro.g54.poker_math.settlement import layer_pots
root=Path('poker_ai_pro_reports/phase5')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(name,data):
    root.mkdir(exist_ok=True,parents=True)
    (root/name).write_text(json.dumps(data,allow_nan=False,ensure_ascii=False),'utf8')
def deal(n,N,seed,pre=False):
    rng=random.Random(seed)
    coeff=([.8,1.2,5,2,2.5] if pre else [1.2,.7,3,2.8,2.6,2.4,2,1.8,1.5][:n])
    choices=[(h,c) for h in classes for c in groups[h]]
    assert len(choices)==1326
    from itertools import accumulate
    tables=[list(accumulate(math.exp(a*(score(h)-1)) for h,c in choices)) for a in coeff]
    count=[Counter() for _ in coeff];phys=[set() for _ in coeff]
    rows=[];scores=[];attempt=0
    while len(rows)<N:
        attempt+=1
        hands=[rng.choices(choices,cum_weights=t)[0] for t in tables]
        used=set(x for h,c in hands for x in c)
        if len(used)<2*n:continue
        b=rng.sample([c for c in DECK if c not in used],5)
        validate_cards([x for h,c in hands for x in c]+b)
        for i,(h,c) in enumerate(hands):
            count[i][h]+=1;phys[i].add(''.join(c))
        ranks=[mask_rank(list(c)+b) for h,c in hands]
        scores.append([sorted(ranks).index(x) for x in ranks])
        rows.append((hands,b))
    coverage=dict(seed=seed,accepted=N,attempts=attempt,alpha=coeff,
        seats=[dict(classes=len(c),physical=len(p),counts=c,physical_seen=sorted(p)) for c,p in zip(count,phys)])
    return rows,np.array(scores),coverage
def leaf(scores,paid,active,log):
    n=len(paid)
    paid=paid.copy();s=paid.index(max(paid))
    refund=max(paid)-sorted(paid)[-2];paid[s]-=refund
    pots=layer_pots(dict.fromkeys(range(n),3),dict(enumerate(paid)),set(active))
    total=sum(paid)+3*n
    assert sum(p.gross for p in pots)==total
    fee=min(.03*total,18)
    u=np.zeros_like(scores,dtype=float)-np.array(paid)
    detail=[]
    for p in pots:
        assert p.eligible and set(p.eligible)<=set(active)
        z=np.full_like(scores,-1);z[:,p.eligible]=scores[:,p.eligible]
        winners=z==z.max(1,keepdims=True)
        u+=winners/winners.sum(1,keepdims=True)*p.gross*(1-fee/total)
        detail.append([p.gross,[i+1 for i in p.eligible]])
    assert np.allclose(u.sum(1),3*n-fee)
    log.update(paid=paid,refund=refund,refund_seat=s+1 if refund else None,layers=detail,rake=fee)
    return u,np.zeros_like(u)
def pregame(rows,scores):
    ids=[np.array([int(score(h[i][0])>=.42)+int(score(h[i][0])>=.65) for h,b in rows]) for i in range(5)]
    logs={}
    def rec(path,queue,paid,active,high):
        if not queue:
            logs[path]={};return leaf(scores,paid,active,logs[path])
        i,*tail=queue
        def move(label,target,remain=tail):
            v=paid.copy();a=active.copy()
            if target:v[i]=target
            else:a.remove(i)
            return rec(path+'/'+str(i+1)+label,remain,v,a,max(high,target))
        if i==4:
            actions=['call60','raise114']
            children=[move('C60',60),move('R114',114,[0,1,2]+([3] if 3 in active else []))]
        else:
            target=48 if i==0 else high
            actions=['fold','call'+str(target)]
            children=[move('F',0),move('C'+str(target),target)]
        return path,i,ids[i],3,actions,children
    return rec('3open60',[3,4,0,1],[3,6,60,0,0],list(range(5)),60),logs
def solve(n,builder,pre,N,iters):
    runs=[];pi=None
    for j in range(2):
        rows,scores,cov=deal(n,N*(1+j),51000+100*j+n+(0 if pre else 1000),pre)
        g,logs=builder(rows,scores)
        if j==0:
            pi=learn(g,n,N,iters)
            for key,values in pi.items():
                for i,v in enumerate(values):
                    if sum(v)==0:values[i]=[.5,.5]
        audit,policy=evaluate(g,n,len(rows),pi)
        runs.append(dict(coverage=cov,audit=audit))
    assert set(p['seat'] for p in policy.values())==set(range(1,n+1))
    return dict(policy=policy,train=runs[0],test=runs[1],leaves=logs,iterations=iters)
if __name__=='__main__':
    r=solve(5,pregame,True,2048,200)
    assert any(o['refund']==54 for o in r['leaves'].values())
    save('52.json',dict(source=sha(__file__),engine=sha('hidden410.py'),score=sha('research47.py'),weights='per combo exp(alpha*(score-1)); reject joint collisions',buckets=[.42,.65],**r))
    print(len(r['leaves']),r['test']['audit']['gain'])

