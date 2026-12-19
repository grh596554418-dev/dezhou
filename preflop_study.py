"""Independent, hypothetical preflop study. No panel or history connection."""
from itertools import combinations, product
from pathlib import Path
from collections import defaultdict
import json, math, random, hashlib, sqlite3, sys
import numpy as np
from poker_ai_pro.g54.poker_math.cards import DECK,RANKS,validate_cards
from poker_ai_pro.g54.poker_math.hand_masks import _parts,_rank

def label(c):
    a,b=sorted(validate_cards(c),key=lambda x:RANKS.index(x[0]),reverse=True)
    return a[0]+b[0]+('' if a[0]==b[0] else 's' if a[1]==b[1] else 'o')
groups=defaultdict(list)
for c in combinations(DECK,2):groups[label(c)].append(c)
classes=sorted(groups)
def expand(weights,dead=()):
    blocked=set(validate_cards(dead)); out={}
    for key,w in weights.items():
        if type(w) not in (int,float) or not math.isfinite(w) or not 0<=w<=1:raise ValueError('weight')
        if key in groups:combos=groups[key]
        else:
            if len(key)!=4:raise ValueError('combo')
            combos=[tuple(sorted(validate_cards((key[:2],key[2:])),key=DECK.index))]
        for c in combos:
            if c in out:raise ValueError('overlap')
            if not blocked.intersection(c):out[c]=w
    return out
def joint(ranges,dead=()):
    if not ranges:
        yield (),1.
        return
    for c,w in expand(ranges[0],dead).items():
        if w:
            for rest,v in joint(ranges[1:],tuple(dead)+c):yield (c,)+rest,w*v

def encode(x):return json.dumps(x,separators=(',',':'),sort_keys=True,allow_nan=False)
def digest(x):return hashlib.sha256(encode(x).encode()).hexdigest()
def select(rows,pos,prefix):
    hits=[r['weights'] for r in rows if r['position']==pos and r['prefix']==prefix]
    if len(hits)!=1:raise ValueError('missing or duplicate range')
    expand(hits[0]);return hits[0]

positions='UTG UTG1 MP LJ HJ CO BTN SB BB'.split()
rules=dict(sb=3,bb=6,ante=3,dealt=9,rake=.03,cap=18,rounding='continuous matched pot incl dead; preflop folds raked',squid=False)
# Stack is total before ante; targets are preflop street totals.
scenarios=[
 ('open',123,[0]*6,'BB'),
 ('limps',183,[0,6,0,6,0,6],'SB'),
 ('large_callers',603,[60,0,60,0,60],'UTG'),
 ('threebet',303,[18,0,54,0],'MP'),
 ('fourbet',603,[18,54,132,0,0],'MP'),
 ('face_jam',183,[0,0,0,0,0,180,0,0],'CO')]
def config(s):
    name,stack,prefix,v=s
    hero=positions[len(prefix)]
    # Unmodelled seats always fold to a shove; if hero folds other strategies do not affect hero utility.
    weights=dict(zip(['AA','QQ','AKs','AJo','KTs','76s'],{
        'open':[1,1,1,1,1,1], 'limps':[.6,.8,1,1,1,1],
        'large_callers':[1,1,1,.65,.5,.3],'threebet':[1,1,1,.3,.4,.2],
        'fourbet':[1,1,1,.05,.05,.03],'face_jam':[1,1,1,.6,.2,.1]}[name]))
    return dict(rules=rules,starting_stack_each=stack,prefix=list(zip(positions,prefix)),hero=hero,villain=v,
        range_rows=[dict(position=hero,prefix=prefix,weights=dict.fromkeys(classes,1.)),
                    dict(position=v,prefix=prefix,weights=weights)],
        model='fold vs shove or call jam; other seats forced fold; showdown; no folded-card conditioning')
def matrix(vs,n,seed):
    rng=random.Random(seed)
    out=np.zeros((len(classes),len(vs),3))
    for i,h in enumerate(classes):
        hero=groups[h][0]
        for j,v in enumerate(vs):
            feasible=[c for c in groups[v] if not set(c).intersection(hero)]
            if not feasible:continue
            decks=[tuple(x for x in DECK if x not in hero+c) for c in feasible]
            total=sq=0
            for _ in range(n):
                u=rng.randrange(len(feasible))
                base=_parts(rng.sample(decks[u],5))
                a=_rank(*_parts(hero,*base))
                b=_rank(*_parts(feasible[u],*base))
                x=float(a>b)+.5*(a==b)
                total+=x;sq+=x*x
            out[i,j]=len(groups[h])*len(feasible),total/n,math.sqrt(max(0,sq-total*total/n)/(n*(n-1)))
    return out

def solve(k,mat,vs,policy=None):
    prefix=[x[1] for x in k['prefix']]
    wh,wv=[select(k['range_rows'],k[key],prefix) for key in ('hero','villain')]
    if set(wv)-set(vs) or set(wh)-set(classes):raise ValueError('class-only study')
    mass=mat[:,:,0]*np.outer([wh.get(h,0) for h in classes],[wv.get(v,0) for v in vs])
    mass/=mass.sum()
    p=36+sum(prefix)
    target=k['starting_stack_each']-3
    old={'BB':6,'SB':3,**dict(k['prefix'])}
    hero=old.get(k['hero'],0);vill=old.get(k['villain'],0)
    pay=target-hero;due=target-vill
    net=lambda x:x-min(.03*x,18)
    called=net(p+pay+due)
    # Main pot when the responder folds must include only matched wagers.
    match=max(old.values())
    win=net(p+match-hero)-(match-hero)
    H=called*mat[:,:,1]-pay
    V=called*(1-mat[:,:,1])-due
    assert np.allclose(H+V,p-min(.03*(p+pay+due),18))
    cond=mass/mass.sum(1,keepdims=True)
    def check(y,x=None):
        ev=(cond*(H*y+win*(1-y))).sum(1)
        if x is None:x=(ev>0).astype(int)
        gain=(mass*V*x[:,None]).sum(0)
        reg=[float(np.dot(mass.sum(1),ev.clip(0)-x*ev)),float((gain.clip(0)-y*gain).sum()) if due else 0.]
        se=np.sqrt(((cond*y*called*mat[:,:,2])**2).sum(1))
        reach=(mass*x[:,None]).sum(0)
        return dict(deviation=reg,hero=x.tolist(),response=y.tolist(),ev=ev.tolist(),se=se.tolist(),
            responder_call_minus_fold=[float(g/r) if r else None for g,r in zip(gain,reach)],pot=p,target=target,cost=pay,action='JAM' if due else 'CALL')
    if policy:return check(np.array(policy['response']),np.array(policy['hero']))
    return min((check(np.array(y)) for y in product([0,1] if due else [1],repeat=len(vs))),key=lambda r:max(r['deviation']))

root=Path('poker_ai_pro_reports/preflop_library_42')
db=root/'research.sqlite'
def query(k,h):
    if h not in groups:h=label((h[:2],h[2:])) if len(h)==4 else None
    if h not in groups:raise ValueError('hand')
    with sqlite3.connect(db.resolve().as_uri()+'?mode=ro',uri=True) as c:
        row=c.execute('select payload from study where id=?',(digest(k),)).fetchone()
    if not row:return None
    r=json.loads(row[0]);i=classes.index(h)
    if digest(r['config'])!=digest(k):raise ValueError('key')
    return dict(scope='RESEARCH_ONLY',hand=h,action=r['test']['action'],frequency=r['test']['hero'][i],fold_ev=0,ev=r['test']['ev'][i],se=r['test']['se'][i],deviation=r['test']['deviation'],response=r['test']['response'],villain_classes=r['vs'])
def build():
    root.mkdir(parents=True,exist_ok=True)
    vs=['AA','QQ','AKs','AJo','KTs','76s']
    mats=[matrix(vs,1600,s) for s in [413,427]]
    provenance=dict(scope='RESEARCH_ONLY',source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),seeds=[413,427],boards_per_pair=1600,vs=vs,classes=classes,numpy=np.__version__,python=sys.version,method='enumerate pure responder policies, hero best response, minimum maximum deviation; independent validation')
    (root/'equity.json').write_text(encode(dict(provenance,matrices=[m.tolist() for m in mats])),'utf8')
    summary={}
    with sqlite3.connect(db) as c:
        c.execute('create table if not exists study(id text primary key,name text unique,payload text)')
        for s in scenarios:
            k=config(s);tr=solve(k,mats[0],vs);te=solve(k,mats[1],vs,tr)
            obj=dict(config=k,vs=vs,train=tr,test=te,provenance=provenance)
            c.execute('insert or replace into study values(?,?,?)',(digest(k),s[0],encode(obj)))
            summary[s[0]]=dict(id=digest(k),hero=k['hero'],responder=k['villain'],pot=te['pot'],active_classes=sum(te['hero']),train=tr['deviation'],test=te['deviation'])
        assert c.execute('pragma integrity_check').fetchone()[0]=='ok'
    (root/'summary.json').write_text(json.dumps(summary,indent=2),'utf8')
    print([(n,x['active_classes'],round(max(x['test']),4)) for n,x in summary.items()])
if __name__=='__main__':
    if len(sys.argv)==1:build()
    else:print(encode(query(config(next(s for s in scenarios if s[0]==sys.argv[1])),sys.argv[2])))

