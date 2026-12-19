"""Hypothetical two-contender continuation after a nine-seat preflop prefix."""
from preflop_study import classes,groups,config,scenarios,matrix,positions,RANKS
from pathlib import Path
import numpy as np,json,hashlib,sys
out=Path('poker_ai_pro_reports/phase_47_48')
def score(h):
    a,b=[RANKS.index(x)+2 for x in h[:2]]
    return min(1,(a+b+8*(a==b)+2*h.endswith('s')-max(0,a-b-1)*.6)/36)
def node(s,ms):
    name,stack,pre,v=s
    if name=='limps':v='BB'
    actor=positions[len(pre)]
    st=stack-3;pot=36+sum(pre)
    old=dict(BB=6,SB=3)
    old.update({p:z for p,z in zip(positions,pre) if z})
    commit=old.get(actor,0);opp=old[v]
    high=max(old.values())
    last=6;cur=6
    for z in pre:
        if z>cur:last=z-cur;cur=z
    assert high==opp
    amounts=sorted(set([high]+([min(st,high+last),min(st,high+max(2*last,pot)),st] if high<st else [])))
    assert all(a==high or a==st or a>=high+last for a in amounts)
    matched=[p for p,z in zip(positions,pre) if z==high and p!=v]
    eligible=[p for i,p in enumerate(positions) if p not in (actor,v) and (i>=len(pre) or pre[i]>0)]
    modeled=[a for a in amounts if a>high or not matched]
    folds={a:eligible for a in modeled}
    assert all(old.get(p,0)<a for a in modeled for p in eligible)
    sharp=dict(open=0,limps=0,large_callers=6,threebet=8,fourbet=12,face_jam=9)[name]
    strength=np.array(list(map(score,classes)))
    pos=(positions.index(v)-4)*.012
    weights=np.exp((strength-1)*sharp)
    # Unacted big blind is uniform. Previous aggression restricts prior mass.
    net=lambda p:p-min(18,p*.03)
    policies={};runs=[]
    for m in ms:
        mass=m[:,:,0]*weights
        cond=mass/mass.sum(1)[:,None]
        ev=[np.zeros(169)];se=[np.zeros(169)]
        for a in modeled:
            pay=a-commit;due=a-opp
            price=due/(pot+pay+due)
            threshold=.25+price+.10*due/st-pos
            y=np.ones(169) if due==0 else 1/(1+np.exp((threshold-strength)*12))
            policies[a]=y.tolist()
            win=net(pot+high-commit)-(high-commit)
            called=net(pot+pay+due)
            ev.append((cond*((1-y)*win+y*(called*m[:,:,1]-pay))).sum(1))
            se.append(np.sqrt(((cond*y*called*m[:,:,2])**2).sum(1)))
        runs.append(dict(ev=np.stack(ev,1).tolist(),se=np.stack(se,1).tolist()))
    train,test=[np.array(r['ev']) for r in runs]
    pick=train.argmax(1)
    loss=test.max(1)-test[np.arange(169),pick]
    return dict(name=name,actor=actor,villain=v,stack=stack,prefix=list(zip(positions,pre)),pot=pot,weights=weights.tolist(),response=policies,fixed_folds=folds,call_unmodeled_matched=matched,actions=['fold']+([] if matched else ['call_to_'+str(high)])+['raise_to_'+str(a) if a!=st else 'jam_to_'+str(st) for a in amounts[1:]],runs=runs,policy=pick.tolist(),changed=int((pick!=test.argmax(1)).sum()),max_loss=float(loss.max()),mean_loss=float(np.average(loss,weights=mass.sum(1))))
def build():
    out.mkdir(exist_ok=True,parents=True)
    path=out/'strata.npz'
    seeds=[4701,4702]
    if '--reuse' in sys.argv:
        with np.load(path) as cache:ms=[cache['train'],cache['test']]
    else:
        ms=[matrix(classes,48,seed) for seed in seeds]
        np.savez_compressed(path,train=ms[0],test=ms[1])
    data=dict(classes=classes,seeds=seeds,n=48,source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),matrix_code=hashlib.sha256(Path('preflop_study.py').read_bytes()).hexdigest(),strata_sha=hashlib.sha256(path.read_bytes()).hexdigest(),nodes=[node(s,ms) for s in scenarios])
    (out/'preflop.json').write_text(json.dumps(data),'utf8')
    print([(k['name'],k['changed']) for k in data['nodes']])
if __name__=='__main__':build()

