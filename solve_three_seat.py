"""Offline restricted three-seat normal-form research. No live execution."""
import random,json,itertools as it,hashlib,math,sys
from pathlib import Path
import numpy as np
from offline_node_audit import key_for,lookup
from poker_ai_pro.g54.poker_math.hand_masks import mask_rank
P=Path('poker_ai_pro_reports')
def sha(b):return hashlib.sha256(b).hexdigest()
def cards(h):return [h[:2],h[2:]]
types=list(it.product(range(2),repeat=3))
def outcomes(k,R,seed):
    rng=random.Random(seed)
    out={}
    for t in types:
        hands=[cards(r[i]) for r,i in zip(R,t)]
        known=k['board']+sum(hands,[])
        assert len(set(known))==len(known)
        deck=[r+s for r in '23456789TJQKA' for s in 'cdhs' if r+s not in known]
        draws=it.combinations(deck,2) if k['street']=='flop' else (rng.sample(deck,5) for _ in range(12000))
        ranks=[]
        for d in draws:
            ranks3=[mask_rank(k['board']+list(d)+h) for h in hands]
            ranks.append([sorted(ranks3).index(v) for v in ranks3])
        scores=np.array(ranks)
        for a,b in it.product([0,1],repeat=2):
            for action in range(3):
                if action!=2 and (a or b):continue
                active=[[0,1,1],[1,1,1],[1,a,b]][action]
                call=k['legal'][1]['additional_cost']
                inc=k['legal'][2]['min_amount']-k['legal'][1]['min_amount']
                paid=np.array([[0,0,0],[call,0,0],[call+inc*bool(a+b),inc*a,inc*b]][action])
                pot=k['pot']+paid.sum()
                fee=min(18,.03*pot)
                s=np.where(active,scores,-1)
                winners=s==s.max(axis=1,keepdims=True)
                pay=winners/winners.sum(axis=1,keepdims=True)*(pot-fee)-paid
                assert np.allclose(pay.sum(axis=1),k['pot']-fee)
                out[t,action,a,b]=pay
    return out

def exact(k,R):
    from poker_ai_pro.g54.poker_math.hand_masks import _parts,_rank,mask_showdown
    from collections import Counter
    counts={};values={}
    n=math.comb(46,5)
    for t in types:
        hands=[cards(r[i]) for r,i in zip(R,t)]
        known=sum(hands,[])
        assert len(set(known))==6 and not k['board']
        deck=[r+s for r in '23456789TJQKA' for s in 'cdhs' if r+s not in known]
        hist=Counter()
        for ix,board in enumerate(it.combinations(deck,5)):
            common=_parts(board)
            a,b,c=(_rank(*_parts(h,*common)) for h in hands)
            if ix%10007==0:
                assert (a,b,c)==tuple(mask_showdown(board,dict(enumerate(hands))).values())
                assert (a,b,c)==tuple(mask_rank(list(board)+h) for h in hands)
            hist[((a>b)+(a>c),(b>a)+(b>c),(c>a)+(c>b))]+=1
        assert len(deck)==46 and sum(hist.values())==n
        counts[''.join(map(str,t))]={''.join(map(str,q)):v for q,v in sorted(hist.items())}
        print(t,n,len(hist),flush=True)
        for x,a,b in [(0,0,0),(1,0,0)]+[(2,i,j) for i,j in it.product(range(2),repeat=2)]:
            active=[[0,1,1],[1,1,1],[1,a,b]][x]
            call=k['legal'][1]['additional_cost']
            inc=k['legal'][2]['min_amount']-k['legal'][1]['min_amount']
            paid=np.array([[0,0,0],[call,0,0],[call+inc*bool(a+b),inc*a,inc*b]][x])
            pot=int(k['pot']+paid.sum())
            fee=min(1800,3*pot)
            units=np.zeros(3,dtype=np.int64)
            for q,v in hist.items():
                s=np.where(active,q,-1)
                winners=s==s.max()
                units+=v*winners*(6//int(winners.sum()))
            assert units.sum()==6*n
            ev=units*(pot*100-fee)/(600*n)-paid
            assert abs(ev.sum()-k['pot']+fee/100)<1e-8
            values[t,x,a,b]=ev[None,:]
    return values,counts

def game(samples):
    avg={i:p.mean(0) for i,p in samples.items()}
    policies=[list(it.product(range(n),repeat=l)) for n,l in [(3,2),(2,2),(2,4)]]
    payoff=np.zeros((9,4,16,3))
    def terminal(t,hero,first,last):
        i,j,l=t
        x=hero[i]
        a=first[j] if x==2 else 0
        b=last[2*l+a] if x==2 else 0
        return t,x,a,b
    for idx in np.ndindex(payoff.shape[:-1]):
        policy=[v[i] for v,i in zip(policies,idx)]
        payoff[idx]=np.mean([avg[terminal(t,*policy)] for t in types],0)
    regrets=np.stack([payoff[...,i].max(axis=i,keepdims=True)-payoff[...,i] for i in range(3)],-1)
    return policies,regrets,terminal

def mixed(samples,init):
    from scipy.optimize import least_squares
    avg={i:p.mean(0) for i,p in samples.items()}
    a=np.array([[avg[t,0,0,0],avg[t,1,0,0]] for t in types])
    b=np.array([[[avg[t,2,i,j] for j in range(2)] for i in range(2)] for t in types])
    h,u,v=np.array(types).T
    def util(z):
        H=z[:6].reshape(2,3);F=z[6:10].reshape(2,2);L=z[10:].reshape(4,2)
        Y=L[2*v[:,None]+np.arange(2)]
        V=(b*Y[:,:,:,None]).sum(2)
        W=(V*F[u,:,None]).sum(1)
        root=np.column_stack((a[:,:,0],W[:,0])).reshape(2,4,3).mean(1)
        first=(V[:,:,1]*H[h,2,None]).reshape(2,2,2,2).mean((0,2))
        last=(b[:,:,:,2]*H[h,2,None,None]*F[u,:,None]).reshape(2,2,2,2,2).mean((0,1)).reshape(4,2)
        return [(H,root),(F,first),(L,last)]
    def residual(z):
        return np.concatenate([np.r_[p.sum(1)-1,(p*(q.max(1,keepdims=True)-q)/100).flatten()] for p,q in util(z)])
    def reg(z):
        return [float((q.max(1)-(q*p).sum(1)).sum()/2) for p,q in util(z)]
    z=np.concatenate([np.eye(n)[list(s)].flatten() for n,s in zip([3,2,2],init)])
    for seed in range(8):
        if max(reg(z))<1e-8:break
        start=z if seed==0 else np.random.default_rng(seed).random(18)
        y=least_squares(residual,start,bounds=(0,1),max_nfev=300,gtol=1e-13,ftol=1e-14,xtol=1e-14).x
        rows=[]
        for p,q in util(y):
            p[p<1e-7]=0
            rows.extend((p/p.sum(1,keepdims=True)).flatten())
        if max(reg(np.array(rows)))<max(reg(z)):z=np.array(rows)
    # Polish indifference on candidate supports, accept only independently improved regret.
    for eps in (1e-3,1e-5,1e-8):
        keep=z>eps
        def expand(x):
            w=np.zeros_like(z);w[keep]=x;return w
        def eq(x):
            rows=[]
            for p,q in util(expand(x)):
                for a,b in zip(p,q):
                    b=b[a!=0]
                    rows.extend([a.sum()-1,*((b[1:]-b[0])/100)])
            return rows
        if max(reg(z))<1e-10:break
        y=expand(least_squares(eq,z[keep],gtol=1e-14).x)
        if y.min()>=0 and max(abs(np.array(eq(y[keep]))))<1e-10 and max(reg(y))<max(reg(z)):z=y
    return [p.tolist() for p,q in util(z)],reg(z)

def run(code,frame,R):
    source=next(P.glob('*full_v47_final_'+code+'/panel.p2g54.jsonl'))
    line=next(l for l in source.read_bytes().splitlines() if json.loads(l)['input_snapshot']['replay']['frame']==frame)
    record=json.loads(line);k=key_for(record)
    assert k['ante']==3 and k['blinds']==[3,6] and k['actor']==1
    seats=[s for s in k['rules']['clockwise_dealt_seats'] if s in k['active']]
    i=seats.index(1);seats=seats[i:]+seats[:i]
    assert seats==[1]+[x['seat'] for x in k['prefix'] if x['kind']=='wager'][-2:]
    assert all(k['remaining'][str(s)]>=k['legal'][2]['min_amount'] for s in seats)
    root=P/('solver_v47_'+code+str(frame));root.mkdir(exist_ok=True)
    def save(n,x):
        b=json.dumps(x,indent=2,allow_nan=False).encode()
        (root/n).write_bytes(b)
        return dict(file=n,sha256=sha(b))
    if code=='a':
        sample,counts=exact(k,R)
        save('orders.json',counts)
    else:sample=outcomes(k,R,491)
    policies,g,leaf=game(sample)
    idx=np.unravel_index(g.max(-1).argmin(),g.shape[:-1])
    pol=[v[i] for v,i in zip(policies,idx)]
    val=sample
    pure=g[idx].tolist()
    pol,train=mixed(sample,pol)
    def parts_for(t,x):
        if x<2:return val[t,x,0,0]
        return sum(val[t,x,a,b]*pol[1][t[1]][a]*pol[2][2*t[2]+a][b] for a,b in it.product(range(2),repeat=2))
    base=np.mean([sum(parts_for(t,x)*pol[0][t[0]][x] for x in range(3)).mean(0) for t in types],0)
    gains=[]
    for seat in range(3):
        orig=pol[seat];scores=[]
        for choice in policies[seat]:
            pol[seat]=np.eye(3 if seat==0 else 2)[list(choice)]
            scores.append(np.mean([sum(parts_for(t,x)[:,seat].mean()*pol[0][t[0]][x] for x in range(3)) for t in types]))
        pol[seat]=orig
        gains.append(max(scores)-base[seat])
    gv=np.maximum(0,gains)
    acts={a['action_type']:[a['min_amount']] for a in k['legal'][:3]}
    assert list(acts)==['FOLD','CALL','RAISE']
    labels=[f'{a}:{v[0]}' for a,v in acts.items()]
    tree=dict(actions=acts,tree=dict(seats=seats,uniform_ranges=R,raise_response='first responder fold/call then last fold/call observing first',future='check down; no more raises; uncalled returned',rake='3% cap 18 matched pot continuous',squid='excluded'))
    save('tree.json',tree)
    combos=[]
    for i,h in enumerate(R[0]):
        ev={};se={}
        for x,label in enumerate(labels):
            parts=[parts_for(t,x)[:,0] for t in types if t[0]==i]
            ev[label]=float(np.mean(parts))
            se[label]=0
        combos.append(dict(cards=cards(h),frequencies={label:pol[0][i][x] for x,label in enumerate(labels)},ev=ev,se=se))
    result=dict(combos=combos,policies=pol,response_encoding='0 fold 1 call; final index 2*handIndex+priorCaller',profiles=576,pure_deviation=pure,train_deviation=train,validation_deviation=gv.tolist(),sampling_error=0,seeds=[],boards_per_type=math.comb(46,5) if code=='a' else 903,selection='pure minimax regret seed then mixed complementarity; ex ante, not sequential')
    gap=float(max(max(train),gv.max()))
    manifest=dict(source='Real prefix; assumed ranges',authorization='Local research',solver_name='normal form enumeration',solver_version='1',strategy_version='1',data_class='SYNTHETIC',unit='chips',value_scope='CHIP_ONLY',record_sha256=sha(line),code_sha256=sha(Path(__file__).read_bytes()),python=sys.version,numpy=np.__version__,actual_gap_bb=gap/6,target_gap_bb=1e-7,convergence_status='CONVERGED' if gap<6e-7 else 'TARGET_NOT_MET',configuration=save('config.json',dict(decision=k,betting_tree=tree)),result=save('result.json',result))
    save('manifest.json',manifest)
    m=root/'manifest.json'
    checks=[lookup(record,[m],root/'tree.json',synthetic=s,approved=[sha(m.read_bytes())]) for s in (True,False)]
    save('validation.json',checks)
    print(frame,seats,pol,train,gv,combos[0],[c['status'] for c in checks])
if __name__=='__main__':
    run('a',1122,[['Ac5h','KsKd'],['QdQh','AsKh'],['JsJh','AdQs']])
    if '--only-preflop' not in sys.argv:run('b',3058,[['KsTh','JdJh'],['QcTc','AhAs'],['7h7s','Ac9c']])

