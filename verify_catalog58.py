"""Independent audit of frozen lab9 restricted OOP policies and size transfers."""
import json, sqlite3, hashlib, sys
from pathlib import Path
from contextlib import closing
from itertools import product
import numpy as np
from poker_ai_pro.g54.poker_math.hand_masks import mask_rank

def digest(data):
    return hashlib.sha256(data).hexdigest()

def game(c):
    board=c['board']
    def valid(cards):
        return [h for h in cards.split() if not set(board).intersection((h[:2],h[2:]))]
    a=valid('AcAd AhKd QhQs 8h8d 7s6s 2s2h JsJd 9d8c 6d5h 3h4h Ks9s')
    b=valid('AcKc AsQd 8c8s JcTh 3d3s 2h6s TcTs KdKh 6h5s Qs9d 5c4c')
    p,t=c['pot'],c['bet']
    def net(n): return n-min(.03*n,18)
    eq=np.zeros((len(a),len(b)))
    w=np.zeros_like(eq)
    for i,j in product(range(len(a)),range(len(b))):
        left,right=a[i],b[j]
        if len({left[:2],left[2:],right[:2],right[2:]})==4:
            x,y=[mask_rank(board+[h[:2],h[2:]]) for h in (left,right)]
            w[i,j]=1
            eq[i,j]=1 if x>y else .5 if x==y else 0
    w/=w.sum()
    # Counterfactual EV differences for each compatible card pair.
    return a,b,w,eq,net(p),net(p+2*t),t

def direct(g):
    a,b,w,e,n,m,t=g
    A=w*(e*m-t-n)
    B=w*((1-e)*m-t)
    D=(w*(1-e)*n).sum(1)
    X,Y=np.zeros(len(a)),np.zeros(len(b))
    R,S=np.zeros((2,len(a))),np.zeros((2,len(b)))
    def mix(z):
        return np.divide(z[1],z.sum(0),out=np.full(z.shape[1],.5),where=z.sum(0)>0)
    for i in range(1,501):
        x,y=mix(R),mix(S)
        for r,z,d in [(R,x,D+A@y),(S,y,x@B)]:
            r[0]=np.maximum(0,r[0]-z*d)
            r[1]=np.maximum(0,r[1]+(1-z)*d)
        X+=i*x
        Y+=i*y
    return X/125250,Y/125250

def response(g,x,y):
    a,b,w,e,n,m,t=g
    check=e*n
    wager=(1-y)*n+y*(e*m-t)
    d=((wager-check)*w).sum(axis=1)
    call=(x[:,None]*w*((1-e)*m-t)).sum(axis=0)
    regrets=np.maximum(d,0)-x*d
    return d,[regrets.sum(),np.sum(np.maximum(call,0)-y*call)],max(regrets/w.sum(axis=1))

def main(folder):
    base=folder/'results'
    db=base/'catalog.sqlite'
    migration=base/'migration.json'
    solver=(folder/'catalog9.py').read_bytes()
    assert digest(solver)=='47b31da1d2a6fa74946d217676af6a79b4eb792ca345b41b612e12b81b1accdf'
    version='f5d9accec74818af44f01d7712404dc2683a0ce1408fb364ac6462d241a16b77'
    cards=Path('../v49check/poker_ai_pro/g54/poker_math/cards.py')
    if cards.is_file():
        assert digest(solver+cards.read_bytes())==version
    with closing(sqlite3.connect(db.resolve().as_uri()+'?mode=ro',uri=True)) as conn:
        assert conn.execute('pragma integrity_check').fetchall()==[('ok',)]
        rows=conn.execute("select id,context,policy,version from nodes where stage='river' order by id").fetchall()
    assert len(rows)==126
    exact={}
    gaps=[]
    hands=[]
    for key,context,raw,v in rows:
        assert digest(context.encode())==key and v==version
        c,r=json.loads(context),json.loads(raw)
        g=game(c)
        assert g[0]==r['oop'] and g[1]==r['ip'] and r['iterations']==500
        x,y=direct(g)
        for z,k in [(x,'bet'),(y,'call')]:
            assert np.allclose(z,r[k],rtol=0,atol=1e-9)
            assert all(0<=p<=1 for p in r[k])
        d,gap,hand=response(g,np.array(r['bet']),np.array(r['call']))
        assert np.allclose(gap,r['gap'],rtol=0,atol=1e-9) and np.allclose(d,r['advantage'],rtol=0,atol=1e-9)
        gaps.append(max(gap))
        hands.append(hand)
        exact[context]=r
    seen={}
    losses=[]
    encode=lambda o: json.dumps(o,sort_keys=True,separators=(',',':'))
    cases=json.loads(migration.read_bytes())['cases']
    for row in cases:
        q,s=row['q'],row['source']
        assert q==dict(s,bet=q['bet']) and 0<abs(q['bet']-s['bet'])<=.1*q['pot']
        key=encode(q)
        if key not in seen:
            g=game(q)
            x,y=direct(g)
            _,gap,_=response(g,x,y)
            _,delta,hand=response(g,np.array(exact[encode(s)]['bet']),y)
            seen[key]=(s,gap,delta[0],hand)
        src,gap,loss,hand=seen[key]
        assert src==s and abs(row['loss']-loss)<1e-8 and np.allclose(gap,row['direct_gap'],atol=1e-8,rtol=0)
        losses.append(loss)
    assert len(seen)==564 and len(losses)==594 and max(gaps)<=.25 and max(losses)<=.31
    stats=dict(source_sha256=digest(db.read_bytes()),migration_sha256=digest(migration.read_bytes()),
        catalog9_sha256=digest(solver),v49_cards_sha256='4f41c1cfd965352c77a5b7558772ce2de586549dcaad021f56d42f6cd0644cf9',
        source_version=version,exact=len(rows),max_gap_chips=max(gaps),max_oop_hand_loss=max(hands),
        perturbations=len(losses),distinct=len(seen),migration_loss_chips=np.percentile(losses,[50,95,100]).tolist(),
        unique_migration_loss_chips=np.percentile([x[2] for x in seen.values()],[50,95,100]).tolist(),
        max_target_gap=max(max(x[1]) for x in seen.values()),max_migrated_oop_hand_loss=max(x[3] for x in seen.values()),
        scope='Range averages only. 500-step target regret matching, independent hand mask evaluator and best responses. No per-hand guarantee.')
    print(stats)
    Path('poker_ai_pro_reports/oracle58.json').write_text(json.dumps(stats,indent=2,allow_nan=False),encoding='utf8')
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    main(Path(sys.argv[1]) if len(sys.argv)>1 else Path('D:/项目/德州/lab9'))
