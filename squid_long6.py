"""Offline only. Seat IDs 1..9. No payout is assumed on unfinished sessions."""
from functools import lru_cache
from math import isfinite,sqrt
from random import Random
from pathlib import Path
import json

SEATS=tuple(range(1,10))
def state(missing):
    m=frozenset(missing)
    if not m or not m<=set(SEATS) or len(m)!=len(missing):raise ValueError('missing seats')
    return m

def advance(missing,main_winners,side_winners=()):
    m=state(missing)
    if main_winners is None:raise ValueError('unknown main pot')
    w=state(main_winners)
    return m-w if len(m)>1 and len(w)==1 else m

def settle(loser,bb=6):
    if loser not in SEATS or not isfinite(bb) or bb<=0:raise ValueError()
    return [6*bb*(-8 if i==loser else 1) for i in SEATS]

def opportunity(weights,solo=.85,boost=1.2):
    """Hypothesis: missing seats play more aggressively. Remaining mass is split."""
    if len(weights)!=9 or not 0<=solo<=1 or not isfinite(boost) or boost<=0 or any(not isfinite(w) or w<=0 for w in weights):raise ValueError()
    def model(m,t):
        raw=[w*(boost if i in m else 1) for i,w in enumerate(weights,1)]
        return [solo*x/sum(raw) for x in raw]
    return model

class Round:
    def __init__(self,model,bb=6):
        self.model=model
        self.bb=bb
        settle(1,bb)
        self.dp=lru_cache(None)(self._dp)
        self.transitions=lru_cache(None)(self._transitions)
    def _transitions(self,m,h):
        # h=None requires stationary probabilities. Otherwise h is hands remaining.
        p=tuple(self.model(m,h))
        if len(p)!=9 or any(not isfinite(v) or v<0 for v in p) or sum(p)>1+1e-12:raise ValueError('invalid probabilities')
        return tuple((i,p[i-1]) for i in sorted(m) if p[i-1]>0)
    def _dp(self,m,h):
        if len(m)==1:return tuple(float(i in m) for i in SEATS)
        if h==0:return (0.,)*9
        moves=self.transitions(m,h)
        z=sum(p for i,p in moves)
        if not z and h is None:return (0.,)*9
        if h is None:
            paths=[(p/z,self.dp(m-{i},None)) for i,p in moves]
        else:
            paths=[(p,self.dp(m-{i},h-1)) for i,p in moves]
            paths.append((max(0,1-z),self.dp(m,h-1)))
        return tuple(sum(p*v[i] for p,v in paths) for i in range(9))
    def value(self,missing,h=None):
        if h is not None and (type(h)!=int or h<0):raise ValueError('remaining hands')
        p=self.dp(state(missing),h)
        un=max(0.,1-sum(p))
        paid=[sum(q*settle(j,self.bb)[i] for j,q in enumerate(p,1)) for i in range(9)]
        return dict(loser=p,unfinished=un,settled_component=paid,ev=paid if un<1e-12 else None)
    def action(self,missing,branches,h=None):
        """branches: (probability, net chip vector excluding squid, main pot winners).
        h includes this hand. Delta is vs the same pre-action state, never add terminal payout again."""
        if len(state(missing))<2 or h==0:raise ValueError('no hand')
        before=self.value(missing,h)
        chips=[0.]*9
        after=[0.]*9
        mass=un=0.
        for p,c,w in branches:
            if len(c)!=9 or not isfinite(p) or p<0 or not all(map(isfinite,c)):raise ValueError()
            a=self.value(advance(missing,w),None if h is None else h-1)
            mass+=p
            un+=p*a['unfinished']
            for i in range(9):
                chips[i]+=p*c[i]
                after[i]+=p*a['settled_component'][i]
        if abs(mass-1)>1e-10:raise ValueError()
        d=[x-y for x,y in zip(after,before['settled_component'])]
        known=before['ev'] is not None and un<1e-12
        return dict(chips=chips,unfinished_before=before['unfinished'],unfinished_after=un,settled_delta=d,
                    squid_delta=d if known else None,total=[x+y for x,y in zip(chips,d)] if known else None)
    def simulate(self,missing,h=None,n=10000,seed=17):
        initial=state(missing)
        exact=self.value(initial,h)
        rng=Random(seed)
        counts=[0]*10
        for _ in range(n):
            m,t=initial,h
            while len(m)>1 and t!=0:
                choices=self.transitions(m,t)
                if not choices and t is None:break
                u=rng.random()
                for i,p in choices:
                    u-=p
                    if u<0:
                        m=m-{i}
                        break
                if t is not None:t-=1
            counts[next(iter(m))-1 if len(m)==1 else 9]+=1
        probs=[x/n for x in counts]
        ref=[*exact['loser'],exact['unfinished']]
        return dict(n=n,seed=seed,frequency=probs,se=[sqrt(p*(1-p)/n) for p in ref],
                    max_abs=max(abs(x-y) for x,y in zip(probs,ref)))

if __name__=='__main__':
    weights=[1.35,.75,1.15,.9,1.05,1,.8,1.1,.95]
    r=Round(opportunity(weights))
    rows=[]
    for k in range(1,9):
        m=SEATS[:k+1]
        for h in (None,12):
            rows.append(dict(remaining=k,missing=m,hands=h,dp=r.value(m,h),mc=r.simulate(m,h,20000,600+k+(h or 0))))
    examples={}
    for m in [(1,2),(2,3),(1,2,3,4)]:
        examples[str(m)]={a:r.action(m,[(p,[48,-48]+[0]*7,[1]),(1-p,[-36,36]+[0]*7,[2])]) for a,p in [('line_A',.35),('line_B',.55)]}
    path=Path('poker_ai_pro_reports/squid_long6')
    path.mkdir(exist_ok=True,parents=True)
    (path/'result.json').write_text(json.dumps(dict(hypothetical=True,weights=weights,solo=.85,boost=1.2,bb=6,rows=rows,examples=examples),indent=2),encoding='utf8')
    print(max(x['mc']['max_abs'] for x in rows))
