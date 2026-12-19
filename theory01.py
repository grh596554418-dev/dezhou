"""Finite two-player zero-sum games with perfect recall. Python 3.11 stdlib."""
from typing import Protocol
from itertools import permutations,product
from collections import defaultdict
import random,json,hashlib
from pathlib import Path

class Game(Protocol):
    root: object
    def payoff(self,s): ... # None outside terminals, otherwise P0 value
    def actor(self,s): ... # -1 chance, 0/1 player
    def outcomes(self,s): ... # iterable of (next state, probability)
    def key(self,s): ... # globally unique information set string
    def actions(self,s): ...
    def step(self,s,a): ...

class Kuhn:
    root=None
    def payoff(self,s):
        if s is None:return
        d,h=s
        if h=='bf':return 1
        if h=='xbf':return -1
        if h in ('xx','bc','xbc'):return (1 if 'JQK'.index(d[0])>'JQK'.index(d[1]) else -1)*(1 if h=='xx' else 2)
    def actor(self,s):return -1 if s is None else len(s[1])%2
    def outcomes(self,s):return [((d,''),1/6) for d in permutations('JQK',2)]
    def key(self,s):return f'{self.actor(s)}:{s[0][self.actor(s)]}:{s[1]}'
    def actions(self,s):return 'fc' if s[1].endswith('b') else 'xb'
    def step(self,s,a):return s[0],s[1]+a

def mix(weights):
    z=sum(weights)
    return [v/z for v in weights] if z else [1/len(weights)]*len(weights)

def solve(g:Game,mode,seed,checkpoints):
    if mode not in ('plus','chance'):raise ValueError(mode)
    rng=random.Random(seed)
    regrets={}
    totals={}
    schema={}
    curve=[]
    def walk(s,r0,r1,q):
        u=g.payoff(s)
        if u is not None:return u
        i=g.actor(s)
        if i==-1:
            outcomes=list(g.outcomes(s))
            if mode=='chance':
                nxt=rng.choices([c for c,p in outcomes],[p for c,p in outcomes])[0]
                return walk(nxt,r0,r1,q)
            return sum(p*walk(c,r0,r1,q*p) for c,p in outcomes)
        k=g.key(s)
        acts=tuple(g.actions(s))
        if schema.setdefault(k,(i,acts))!=(i,acts):raise ValueError(k)
        r=regrets.setdefault(k,[0.]*len(acts))
        pi=mix([max(0,x) for x in r])
        vals=[walk(g.step(s,a),r0 if i else r0*p,r1*p if i else r1,q) for a,p in zip(acts,pi)]
        ev=sum(p*v for p,v in zip(pi,vals))
        if target in (i,None):
            change=delta.setdefault(k,[0.]*len(acts))
            avg=totals.setdefault(k,[0.]*len(acts))
            for j,v in enumerate(vals):
                change[j]+=q*(r1 if i==0 else -r0)*(v-ev)
                avg[j]+=q*(r0 if i==0 else r1)*pi[j]*(t if mode=='plus' else 1)
        return ev
    for t in range(1,max(checkpoints)+1):
        for target in ((0,1) if mode=='plus' else (None,)):
            delta={}
            walk(g.root,1.,1.,1.)
            for k,d in delta.items():
                for j,x in enumerate(d):
                    v=regrets[k][j]+x
                    regrets[k][j]=max(0,v) if mode=='plus' else v
        if t in checkpoints:
            policy={k:dict(zip(schema[k][1],mix(v))) for k,v in totals.items()}
            curve.append(dict(iterations=t,**audit(g,policy)))
    return dict(mode=mode,seed=seed,curve=curve,policy=policy)

def audit(g,policy):
    # Enumerate complete pure responses, one choice per infoset, never per deal.
    sets=[{},{}]
    def value(s,who=None,response=None):
        u=g.payoff(s)
        if u is not None:return u
        i=g.actor(s)
        if i==-1:return sum(p*value(c,who,response) for c,p in g.outcomes(s))
        k=g.key(s)
        acts=g.actions(s)
        sets[i][k]=acts
        if i==who:return value(g.step(s,response[k]),who,response)
        pi=policy.get(k,{a:1/len(acts) for a in acts})
        return sum(pi[a]*value(g.step(s,a),who,response) for a in acts)
    ev=value(g.root)
    best=[max((1-2*i)*value(g.root,i,dict(zip(keys,choice))) for choice in product(*keys.values())) for i,keys in enumerate(sets)]
    return dict(value=ev,best=best,gain=[best[0]-ev,best[1]+ev],nashconv=sum(best),exploitability=sum(best)/2)

if __name__=='__main__':
    runs=[solve(Kuhn(),m,s,[10,100,1000,n]) for m,s,n in [('plus',0,5000),('chance',271,100000),('chance',272,100000),('chance',273,100000)]]
    out=Path('poker_ai_pro_reports/theory01')
    out.mkdir(parents=True,exist_ok=True)
    for r in runs:print(r['mode'],r['seed'],r['curve'][-1])
    (out/'kuhn.json').write_text(json.dumps(dict(source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),target=-1/18,runs=runs),indent=2),encoding='utf8')

