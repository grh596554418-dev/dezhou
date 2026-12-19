from research49 import np,save,sha
from poker_ai_pro.g54.poker_math.hand_masks import mask_rank
from poker_ai_pro.g54.poker_math.cards import DECK,validate_cards
import random,itertools,sys
R=[['AhQh','8c9c'],['KdKc','AcTc'],['JsTs','7d7h'],['Ad5d','AhKh'],['8h8c','AsJc'],['6h6c','3h3c'],['AsKs','9d9s'],['JcJh','7s6s'],['QdQc','TdTh']]
W=[.56,.42,.63,.35,.66,.54,.52,.46,.41]
F=['Qs','Jd','4s'];T=['2h','9h','Qc','8d']
def chance(n,seed,size,cross):
    rng=random.Random(seed);types=[];scores=[];turn=[]
    while len(types)<size:
        t=[int(rng.random()>=w) for w in W[:n]]
        hands=[[h[:2],h[2:]] for h in (R[i][x] for i,x in enumerate(t))]
        used=sum(hands,[])+F
        if len(set(used))!=len(used):continue
        if cross:
            j=rng.randrange(len(T))
            if T[j] in used:continue
            used=used+[T[j]];turn.append(j)
        board=used[2*n:]+rng.sample([c for c in DECK if c not in used],1 if cross else 2)
        validate_cards(sum(hands,[])+board)
        vals=[mask_rank(h+board) for h in hands]
        scores.append([sorted(vals).index(v) for v in vals]);types.append(t)
    return np.array(types),np.array(scores),np.array(turn)
# Node identifies actor and observable path. Forced moves encoded in path labels.
def simple(n):
    def callers(i,paid):
        if i==n:return ('end',paid)
        return (i,False,{'fold':callers(i+1,paid+[0]),'call12':callers(i+1,paid+[12])})
    return (0,False,{'check_down':('end',[0]*n),'bet12':callers(1,[12])})
def streets():
    # SB bets 12. BB may raise to 24; BTN may reraise to 36. Others match.
    def turn(p):
        return (0,True,{'check_down':('end',[p]*3),'bet30_BBcalls':(2,True,{'fold':('end',[p+30,p+30,-p]),'call30':('end',[p+30]*3)})})
    return (1,False,{'call12_BTNcalls':turn(12),'raise24':(2,False,{'call24_SBcalls':turn(24),'reraise36_SB_BB_call':turn(36)})})
def game(n,seed,size,cross,fish):
    typ,scores,turn=chance(n,seed,size,cross)
    def node(tree,path):
        if tree[0]=='end':
            p=np.array(tree[1]);paid=abs(p)
            if not cross and sum(p>0)==1:paid=paid*0
            live=p>=0 if cross else (p>0 if p.any() else np.ones(n,bool))
            gross=(45 if cross else 9*n)+paid.sum()
            ranks=np.where(live,scores,-1)
            win=ranks==ranks.max(1,keepdims=True);cnt=win.sum(1)
            chip=win/cnt[:,None]*(gross-min(.03*gross,18))-paid
            assert np.allclose(chip.sum(1),gross-min(.03*gross,18)-paid.sum())
            squid=np.zeros_like(chip)
            if fish:
                # 1 and 3 unmarked, seven marked incl. six earlier folders.
                squid[:,1]=36
                diff=162*((win[:,0]&(cnt==1)).astype(int)-(win[:,2]&(cnt==1)).astype(int))
                squid[:,0]=-126+diff;squid[:,2]=-126-diff
                assert np.all(squid.sum(1)+216==0)
            return (chip,squid)
        i,later,branches=tree
        ids=typ[:,i]+(2*turn if later else 0)
        keys=2*len(T) if later else 2
        assert np.all(np.bincount(ids,minlength=keys)>0)
        return (path,i,ids,keys,list(branches),[node(v,path+'/'+k) for k,v in branches.items()])
    return node(streets() if cross else simple(n),'SBbet12' if cross else 'root')
def learn(g,n,N,iters):
    regrets={};avg={};ones=np.ones((n,N))
    def visit(z,reach,t):
        if len(z)==2:return z[0]+z[1]
        key,i,ids,L,moves,children=z
        if key not in regrets:regrets[key]=np.zeros((L,2));avg[key]=np.zeros((L,2))
        r=regrets[key];den=r.sum(1)
        p=r[:,0]/np.where(den>0,den,1);p[den==0]=.5
        y=p[ids];own=reach[i].copy()
        prob=np.column_stack([p,1-p])
        avg[key]+=t*prob*np.bincount(ids,own,minlength=L)[:,None]
        reach[i]=own*y;u=visit(children[0],reach,t)
        reach[i]=own*(1-y);v=visit(children[1],reach,t)
        reach[i]=own
        others=np.prod(reach[:i],axis=0)*np.prod(reach[i+1:],axis=0)
        delta=np.bincount(ids,others*(u[:,i]-v[:,i]),minlength=L)
        r[:,0]+=delta*(1-p);r[:,1]-=delta*p
        np.maximum(0,r,out=r)
        return v+(u-v)*y[:,None]
    for t in range(1,iters+1):visit(g,ones,t)
    return {k:(v/np.where(v.sum(1,keepdims=True)>0,v.sum(1,keepdims=True),1)).tolist() for k,v in avg.items()}
def evaluate(g,n,N,pi):
    paths={};policy={}
    def visit(z,best,reach):
        if len(z)==2:return np.column_stack(z)
        key,i,ids,L,moves,children=z
        p=np.array(pi[key])[:,0];y=p[ids]
        if best<0:
            paths[key]=[float((reach*q).mean()) for q in [y,1-y]]
            policy[key]=dict(seat=i+1,moves=moves,rows=pi[key])
        a,b=[visit(c,best,reach if best==i else reach*q) for c,q in zip(children,[y,1-y])]
        if best==i:
            diff=(a[:,i]+a[:,i+n])-(b[:,i]+b[:,i+n])
            y=(np.bincount(ids,reach*diff,minlength=L)>=0)[ids].astype(float)
        return b+(a-b)*y[:,None]
    val=visit(g,-1,np.ones(N));pay=val[:,:n]+val[:,n:]
    gains=[];se=[]
    for i in range(n):
        br=visit(g,i,np.ones(N))
        change=br[:,i]+br[:,i+n]-pay[:,i]
        gains.append(float(change.mean()));se.append(float(change.std(ddof=1)/N**.5))
    assert min(gains)>-1e-7
    return dict(chips=val[:,:n].mean(0).tolist(),squid=val[:,n:].mean(0).tolist(),gain=gains,paired_se=se,reach=paths),policy
def solve(n,cross=False,fish=False):
    N=1024 if cross else 384;iters=320 if cross else 100
    seed=4100+n
    g=game(n,seed,N,cross,fish)
    pi=learn(g,n,N,iters)
    tr,policy=evaluate(g,n,N,pi)
    ev,_=evaluate(game(n,seed+100,2*N,cross,fish),n,2*N,pi)
    print(n,fish,round(max(tr['gain']),4),round(max(ev['gain']),4),flush=True)
    return dict(seeds=[seed,seed+100],samples=[N,2*N],iterations=iters,policy=policy,train=tr,test=ev)
if __name__=='__main__':
    meta=dict(source=sha(__file__),ranges=R,first_combo_weights=W,flop=F,turns=T,info='only own type + path; turn row=2*turnIndex+type',rules='3/6 ante3 rake3% cap18 continuous; folds raked; no extra bets after tree')
    save('410.json',dict(meta,cases={n:solve(n) for n in range(3,10)}))
    save('411.json',dict(meta,chips=solve(3,True),squid=solve(3,True,True)))


