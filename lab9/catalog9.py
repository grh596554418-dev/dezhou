"""Offline strategy catalogue. Similarity never yields an action recommendation."""
from common9 import *
from poker_ai_pro.g54.poker_math.cards import best_rank,validate_cards
from itertools import permutations,product
import sqlite3, numpy as np
database=out/'catalog.sqlite'
def canon(board):
    validate_cards(board)
    if len(board)!=5:raise ValueError('river')
    def recolor(q):
        m=dict(zip('cdhs',q))
        cards=[a+m[b] for a,b in board]
        return tuple(sorted(cards[:3])+cards[3:])
    return min(map(recolor,permutations('cdhs')))
boards=['2c 7d Jh Qs 3c','4c 5c 7h Tc Kc','3s 4h 5d 6d 7s','Qc Qd 9h 2c Ah','8s 9s Ts 2c 3d','Ac Kd Qh Js Tc']
def config(b,p,bet,eff):
    return dict(street='river',board=list(canon(b.split())),pot=p,bet=bet,stack=eff,bb=6,sb=3,ante=3,
        rate=.03,cap=18,game='chips',dealt=2,active=2,actor='OOP',route=f'open_to_{(p-6)//2}/call/check-check/check-check',tree='checkdown-or-bet/call-fold',
        ranges='canonical_disjoint_v1',unit='chips')
def solve(k):
    # Equally weighted hands per seat on canonical suits. Reject physical conflicts.
    b=k['board']
    def ranks(cards):
        r=[]
        for h in cards.split():
            if set([h[:2],h[2:]])&set(b):continue
            r.append((h,best_rank(b+[h[:2],h[2:]])))
        return r
    a=ranks('AcAd AhKd QhQs 8h8d 7s6s 2s2h JsJd 9d8c 6d5h 3h4h Ks9s')
    v=ranks('AcKc AsQd 8c8s JcTh 3d3s 2h6s TcTs KdKh 6h5s Qs9d 5c4c')
    w=np.array([[not {x[:2],x[2:]}&{y[:2],y[2:]} for y,_ in v] for x,_ in a],float)
    assert min(w.sum(0))>0 and min(w.sum(1))>0
    w/=w.sum()
    eq=np.array([[(i>j)+.5*(i==j) for _,j in v] for _,i in a])
    p=k['pot'];t=k['bet']
    assert 6<=t<=k['stack']
    net=lambda z:z-min(k['cap'],k['rate']*z)
    # Player 1 chooses bet vs free showdown; player 2 chooses call vs fold.
    A=w*(eq*net(p+2*t)-t-net(p))
    B=w*((1-eq)*net(p+2*t)-t)
    D=(w*(1-eq)*net(p)).sum(1)
    def gain(x,y):
        g=D+A@y; h=x@B
        return g,h
    def profile(r):
        s=r.sum(0)
        return np.divide(r[1],s,out=np.full_like(s,.5),where=s>0)
    rx=np.zeros((2,len(a)));ry=np.zeros((2,len(v)))
    X=Y=0.;T=500
    for i in range(1,T+1):
        x,y=profile(rx),profile(ry)
        g,h=gain(x,y)
        for r,f,z in [(rx,g,x),(ry,h,y)]:
            r[0]-=z*f;r[1]+=(1-z)*f
            np.maximum(0,r,out=r)
        X=X+i*x;Y=Y+i*y
    x=X/(T*(T+1)/2);y=Y/(T*(T+1)/2)
    g,h=gain(x,y)
    gaps=[float(sum(f.clip(0)-f*z)) for f,z in [(g,x),(h,y)]]
    return dict(oop=[h for h,_ in a],ip=[h for h,_ in v],bet=x.tolist(),call=y.tolist(),advantage=g.tolist(),gap=gaps,iterations=T)
def connect():
    c=sqlite3.connect(database)
    c.execute("create table if not exists nodes(id text primary key,stage text,context text,policy text,version text)")
    return c
def version():
    return sha(Path(__file__).read_bytes()+(project/'poker_ai_pro/g54/poker_math/cards.py').read_bytes())
def cache(c,k):
    v=version();key=sha(dump(k).encode())
    row=c.execute("select policy from nodes where id=? and version=?",(key,v)).fetchone()
    if row:return json.loads(row[0]),True
    r=solve(k)
    c.execute("insert or replace into nodes values(?,?,?,?,?)",(key,'river',dump(k),dump(r),v))
    return r,False
def build():
    out.mkdir(exist_ok=True)
    v=version()
    hits=0
    with connect() as c:
        c.execute("delete from nodes where stage='river' and version!=?",(v,))
        for b,p,f in product(boards,[60,120,240],[.25,.5,.75,1,1.25,1.5,2]):
            r,cached=cache(c,config(b,p,round(p*f),600))
            assert all(np.isfinite(r['gap']))
            hits+=cached
        # Non-river sources have their own incompatible abstractions. Index as evidence only.
        c.execute("delete from nodes where stage!='river'")
        for path in sorted([here/'kuhn.json',project/'poker_ai_pro_reports/squid_long6/result.json']+[out/(f+'.json') for f in ['pre','pre_base','pre3','pre_check','post3','post4','post5']]):
            if path.name in ['catalog.json','migration.json','acceptance.json'] or path.stat().st_size>80_000_000:continue
            name=path.relative_to(here).as_posix() if here in path.parents else 'squid_long6/result.json'
            if name.startswith('results/tmp'):continue
            src=path.read_bytes()
            data=json.loads(src)
            group={'pre':'rows','post3':'cases','post4':'results','post5':'routes','result':'rows'}.get(path.stem)
            if group:
                for i,row in enumerate(data[group]):
                    info=dict(file=name,index=i,scope='experiment',**{k:row[k] for k in ('seat','depth','n','board','hand','missing','hands','events') if k in row})
                    c.execute("insert into nodes values(?,?,?,?,?)",(name+'#'+str(i),path.stem,dump(info),dump(row),sha(src)))
            c.execute("insert or replace into nodes values(?,?,?,?,?)",('evidence:'+name,'evidence',dump({'file':name}),None,sha(src)))
        totals=dict(c.execute('select stage,count(*) from nodes group by stage'))
        assert c.execute('pragma integrity_check').fetchone()[0]=='ok'
    c.close()
    save('catalog.json',dict(rows=totals,cache_hits=hits,version=v))
    print(totals,hits)
def read_nodes():
    with sqlite3.connect(database.as_uri()+'?mode=ro',uri=True) as c:
        result=[(json.loads(a),json.loads(b)) for a,b in c.execute("select context,policy from nodes where stage='river' and version=?",(version(),))]
    c.close()
    return result
def find(q,rows):
    # Caller must supply the full abstract game, including the private range assumption.
    if not isinstance(q,dict) or not rows or q.keys()!=rows[0][0].keys():return 'L4',None
    try:
        q=dict(q,board=list(canon(q['board'])))
        if any(type(q[f])!=int or q[f]<=0 for f in ['pot','stack','bet']) or not 6<=q['bet']<=q['stack']:return 'L4',None
    except (ValueError,TypeError,IndexError):return 'L4',None
    pool=[]
    for k,v in rows:
        if q==k:return 'L1',(k,v)
        if any(q[f]!=k[f] for f in k if f not in ('pot','stack','bet')):continue
        d=[abs(q['pot']/k['pot']-1),abs(q['stack']/k['stack']-1),
          abs(q['stack']*k['pot']/(k['stack']*q['pot'])-1),abs(q['bet']/q['pot']-k['bet']/k['pot'])]
        if max(d)<=.10000001 and (q['bet']==q['stack'])==(k['bet']==k['stack']):pool.append((sum(d),k,v))
    if not pool:return 'L4',None
    _,k,v=min(pool,key=lambda z:z[0])
    return 'L2',(k,v)
def evaluate():
    rows=read_nodes();tests=[];reject=0
    assert len(rows)==126
    for k,v in rows:
        assert find(k,rows)[0]=='L1'
        q=dict(k,board=[x[0]+'dhsc'['cdhs'.index(x[1])] for x in k['board']])
        assert find(q,rows)[0]=='L1'
        for bad in [dict(k,game='squid'),dict(k,active=3),dict(k,route='raise'),dict(k,stack=100),dict(k,board=['Ad']*5),dict(k,future=True)]:
            assert find(bad,rows)[0]=='L4'
        for delta in (-.08,-.04,.04,.08,.16):
            query=dict(k,bet=round(k['bet']+delta*k['pot']))
            level,pair=find(query,rows)
            if level=='L4':
                reject+=1
                continue
            assert level=='L2'
            source,policy=pair
            direct=solve(query)
            assert policy['oop']==direct['oop']
            g=np.array(direct['advantage'])
            gap=float(g@(np.array(direct['bet'])-policy['bet']))
            loss=float(g.clip(0).sum()-g@policy['bet'])
            tests.append(dict(q=query,source=source,direct_gap=direct['gap'],difference=gap,loss=loss))
    vals=[t['loss'] for t in tests]
    result=dict(count=len(vals),rejected=reject,loss_quantiles=np.percentile(vals,[50,95,100]).tolist(),
        mean_loss=float(np.mean(vals)),max_direct_gain=max(max(t['direct_gap']) for t in tests),cases=tests)
    save('migration.json',result)
    print({k:v for k,v in result.items() if k!='cases'})
if __name__=='__main__':
    {'build':build,'evaluate':evaluate}[sys.argv[1]]()
