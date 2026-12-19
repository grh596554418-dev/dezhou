"""Restricted Bayesian river game, not a deployable strategy."""
import json, hashlib, sys, itertools
from pathlib import Path
import numpy as np, scipy
from scipy.optimize import milp, Bounds, LinearConstraint
from poker_ai_pro.g54.poker_math.hand_masks import mask_rank
from offline_node_audit import key_for, lookup
H=['6hTs','QhQd','AcKd','7h8h']
V=['QcTd','AsAh','3c4c','9c9h']
def cards(h):return [h[:2],h[2:]]
sha=lambda b:hashlib.sha256(b).hexdigest()
def solve(k,hs,vs,bets):
    p=k['pot'];board=k['board']
    n,m=len(hs),len(vs)
    a=len(bets)+2
    assert len(set(board+sum(map(cards,hs+vs),[])))==len(board)+2*(n+m)
    net=lambda x:x-min(.03*x,18)
    rank=lambda h:mask_rank(board+cards(h))
    w=np.array([[float(rank(h)>rank(v))+.5*(rank(h)==rank(v)) for v in vs] for h in hs])
    # Variables: each private type has a simplex and a best response value.
    groups=[(i,a) for i in range(n)]+[((j,b),2) for j in range(m) for b in range(len(bets))]
    offset={};N=0
    for g,l in groups:offset[g]=np.arange(N,N+l);N+=l
    L=2*N+len(groups)
    U=np.zeros((N,L));c=np.zeros(N)
    for i in range(n):
        f,ch,*bs=offset[i]
        c[ch]=net(p)*w[i].mean()
        for j in range(m):
            for b,t in enumerate(bets):
                fold,call=offset[j,b]
                U[bs[b],fold]=net(p)/m
                U[bs[b],call]=(net(p+2*t)*w[i,j]-t)/m
                U[call,bs[b]]=(net(p+2*t)*(1-w[i,j])-t)/n
    M=4*(p+max(bets))
    rows=[];lo=[];hi=[]
    def add(row,l,h):rows.append(row);lo.append(l);hi.append(h)
    I=np.eye(L)
    for d,(g,l) in enumerate(groups):
        ids=offset[g]
        add(I[ids].sum(0),1,1)
        for r in ids:
            add(I[r]-I[N+r],-1,0)
            gap=I[2*N+d]-U[r]
            add(gap,c[r],M)
            add(gap+M*I[N+r],-M,M+c[r])
    res=milp(np.zeros(L),integrality=np.r_[np.zeros(N),np.ones(N),np.zeros(len(groups))],
        bounds=Bounds(np.zeros(L),np.r_[np.ones(2*N),np.full(len(groups),M)]),
        constraints=LinearConstraint(rows,lo,hi),options={'time_limit':30})
    assert res.success,res.message
    x=np.clip(res.x,0,1)
    X=np.array([x[offset[i]] for i in range(n)])
    Y=np.array([[x[offset[j,b]] for b in range(len(bets))] for j in range(m)])
    assert np.allclose(X.sum(1),1) and np.allclose(Y.sum(2),1)
    # Independent direct terminal enumeration; uncalled excess refunded.
    ev=np.zeros_like(X);ve=np.zeros_like(Y)
    for i,j in itertools.product(range(n),range(m)):
        ev[i,1]+=net(p)*w[i,j]/m
        for b,t in enumerate(bets):
            h=net(p+2*t)*w[i,j]-t
            v=net(p+2*t)*(1-w[i,j])-t
            assert abs(h+v-(p-min(.03*(p+2*t),18)))<1e-8
            ev[i,b+2]+=(Y[j,b,0]*net(p)+Y[j,b,1]*h)/m
            ve[j,b,1]+=X[i,b+2]*v/n
    hg=(ev.max(1)-(X*ev).sum(1)).mean()
    vg=(ve.max(2)-(Y*ve).sum(2)).sum()/m
    gap=max(0.,float(hg),float(vg))
    assert gap<1e-6
    labels=['FOLD:0','CHECK:0']+[('ALL_IN:' if t==k['remaining'][str(k['actor'])] else 'BET:')+str(t) for t in bets]
    combos=[dict(cards=cards(h),frequencies=dict(zip(labels,X[i])),ev=dict(zip(labels,ev[i]))) for i,h in enumerate(hs)]
    responses=[]
    for j,v in enumerate(vs):
        for b,t in enumerate(bets):
            reach=X[:,b+2].mean()
            responses.append(dict(cards=cards(v),bet=t,fold_call=Y[j,b].tolist(),reach=reach,fold_call_ev=(ve[j,b]/reach).tolist() if reach>1e-10 else None))
    return dict(combos=combos,responses=responses,deviation_chips=[float(hg),float(vg)],gap=gap,solver=res.message)
def main():
    root=Path('poker_ai_pro_reports')
    out=root/'solver_v47_river';out.mkdir(exist_ok=True)
    source=next(root.glob('*full_v47_final_b/panel.p2g54.jsonl'))
    line=next(l for l in source.read_bytes().splitlines() if json.loads(l)['input_snapshot']['replay']['frame']==4942)
    r=json.loads(line);k=key_for(r)
    assert k['active']==[1,8] and k['blinds']==[3,6] and k['ante']==3 and k['pot']==105
    cap=min(k['remaining'][str(i)] for i in k['active'])
    jam=k['remaining']['1']
    tree=dict(actions={'CHECK':[0],'FOLD':[0],'BET':[70],'ALL_IN':[jam]},tree=dict(check='forced check back',facing_bet=['fold','call'],effective=[70,cap],rake='3% continuous capped 18 on matched pot including dead chips',squid='excluded',uniform_independent=[H,V]))
    result=solve(k,H,V,[70,cap])
    for row in result['combos'] if jam>cap else []:
        for col in ['frequencies','ev']:row[col]['ALL_IN:'+str(jam)]=row[col].pop('BET:'+str(cap))
    def save(name,obj):
        b=json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False).encode()
        (out/name).write_bytes(b)
        return dict(file=name,sha256=sha(b))
    save('tree.json',tree)
    from scipy.optimize._highspy import _core
    provenance={str(p):sha(Path(p).read_bytes()) for p in [Path(__file__).name,source,'poker_ai_pro/g54/poker_math/hand_masks.py',_core.__file__]}
    manifest=dict(data_class='SYNTHETIC',unit='chips',value_scope='CHIP_ONLY',source='Real ledger with hypothetical ranges and restricted actions',authorization='Local synthetic study',solver_name='SciPy milp HiGHS',solver_version=scipy.__version__,numpy=np.__version__,strategy_version='river-restricted-1',convergence_status='CONVERGED',actual_gap_bb=result['gap']/6,target_gap_bb=1e-6/6,hashes=provenance,record_sha256=sha(line),configuration=save('config.json',dict(decision=k,betting_tree=tree)),result=save('result.json',result))
    save('manifest.json',manifest)
    path=out/'manifest.json'
    yes=lookup(r,[path],out/'tree.json',synthetic=True)
    no=lookup(r,[path],out/'tree.json',approved=[sha(path.read_bytes())])
    assert yes['status']=='SYNTHETIC_MATCH' and no['status']=='NO_MATCH'
    save('validation.json',dict(offline=yes,formal=no))
    print(result['deviation_chips'],result['combos'][0],yes['status'],no['status'])
if __name__=='__main__':main()


