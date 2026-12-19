import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,json,hashlib
from pathlib import Path
root=Path('poker_ai_pro_reports/phase49_411')
prev=Path('poker_ai_pro_reports/phase_47_48')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(name,obj):
    root.mkdir(exist_ok=True,parents=True)
    (root/name).write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False),'utf8')
def norm(r):
    z=r.sum(-1,keepdims=True)
    return np.divide(r,z,out=np.full_like(r,1/r.shape[-1]),where=z>0)
def build(n,m):
    mass=m[:,:,0]*n['weights'];mass/=mass.sum()
    p=n['pot'];v=max([6]+[z for _,z in n['prefix']])
    net=lambda x:x-min(.03*x,18)
    hero=6 if n['actor']=='BB' else 0
    win=net(p+v-hero)-(v-hero)
    A=[];B=[];forced=[]
    for action in n['actions'][1:]:
        target=int(action.split('_')[-1])
        pay=target-hero;due=target-v
        called=net(p+pay+due)
        A.append(mass*(called*m[:,:,1]-pay-win))
        B.append((mass*(called*(1-m[:,:,1])-due)).T)
        forced.append(due==0)
    A,B=np.array(A),np.array(B)
    w=mass.sum(1)
    def payoff(x,y):
        hero=np.vstack([np.zeros_like(w),win*w+(A@y[:,:,None])[:,:,0]]).T
        vill=(B@x[:,1:].T[:,:,None])[:,:,0]
        vill[forced]=0
        return hero,vill
    return payoff,w,forced
def study(n,train,test,T=3000):
    pay,w,forced=build(n,train)
    rx=np.zeros((169,len(n['actions'])));ry=np.zeros((len(forced),169,2))
    X=rx.copy();Y=ry[:,:,0].copy()
    for t in range(1,T+1):
        x=norm(rx);y=norm(ry)[:,:,1];y[forced]=1
        X+=t*x;Y+=t*y
        a,b=pay(x,y)
        rx=np.maximum(0,rx+a-(x*a).sum(1,keepdims=True))
        ry[:,:,0]=np.maximum(0,ry[:,:,0]-b*y)
        ry[:,:,1]=np.maximum(0,ry[:,:,1]+b*(1-y))
    x=X/(T*(T+1)/2);y=Y/(T*(T+1)/2)
    def check(m):
        a,b=build(n,m)[0](x,y)
        return dict(gain=[float((a.max(1)-(a*x).sum(1)).sum()),float((b.clip(0)-b*y).sum())],hero_ev=(a/w[:,None]).tolist(),villain_weighted_call_advantage=b.tolist())
    z=w@x
    return dict(actions=n['actions'],actor=n['actor'],villain=n['villain'],omitted=n['call_unmodeled_matched'],folds=n['fixed_folds'],weights=n['weights'],hero=x.tolist(),response=y.tolist(),mix=z.tolist(),jam=float(sum(f for a,f in zip(n['actions'],z) if a.startswith('jam'))),train=check(train),test=check(test))
if __name__=='__main__':
    d=json.loads((prev/'preflop.json').read_bytes());m=np.load(prev/'strata.npz')
    assert sha(prev/'strata.npz')==d['strata_sha']
    results={n['name']:study(n,m['train'],m['test']) for n in d['nodes']}
    save('49.json',dict(source=sha(__file__),prior=sha(prev/'preflop.json'),strata=d['strata_sha'],iterations=3000,classes=d['classes'],results=results))
    for k,r in results.items():print(k,round(r['jam'],4),np.round(r['train']['gain'],5),np.round(r['test']['gain'],5))

