"""Separate synthetic studies. Every seat's cards are fixed, never passed to an action policy."""
from offline_street_study import *
from functools import lru_cache
import numpy as np
root=Path('poker_ai_pro_reports/offline_43_44')
def boards(n,pre,seed,size):
    used=validate_cards(sum(([h[:2],h[2:]] for h in holes[:n]),[])+([] if pre else flop))
    deck=[c for c in DECK if c not in used]
    rng=random.Random(seed)
    return [rng.sample(deck,5) if pre else flop+rng.sample(deck,2) for _ in range(size)]
def terminal(last):
    if last is None:return None
    if last not in range(1,10):raise ValueError('payer')
    result=[-288 if s==last else 36 for s in range(1,10)]
    assert sum(result)==0
    return result
def utility(winners,missing,award):
    if missing is None or award is None:return None
    if len(set(missing))!=2 or not set(missing)<=set(range(1,10)):raise ValueError('two missing required')
    if award not in ('solo_main','equal'):raise ValueError('scenario')
    # One award remaining. Otherwise each unmarked player pays with probability one half.
    candidates=set(missing)
    if award=='solo_main' and len(winners)==1:candidates-=set(winners)
    v=np.mean([terminal(s) for s in candidates],axis=0)
    assert abs(sum(v))<1e-9
    return v
def population():
    result=[]
    for n in range(3,10):
        for pre in [False,True]:
            runs=[]
            for seed in (601,602):
                rows=[play(n,b,60 if pre else 12,pre=pre,full=True) for b in boards(n,pre,seed,128)]
                assert all(len(r['layers'][0]['eligible'])==n and not r['dead'] for r in rows)
                if pre:
                    assert all([x[0] for x in r['actions'][0]['actions']]==list(range(3,n+1))+[1,2] for r in rows)
                    assert all(len(r['layers'])==2 and len(r['layers'][1]['eligible'])==n-1 for r in rows)
                ev=np.array([r['net'] for r in rows])
                runs.append(dict(seed=seed,ev=ev.mean(0).tolist(),se=(ev.std(0,ddof=1)/128**.5).tolist()))
            result.append(dict(n=n,pre=pre,batches=runs,trace=rows[0],max_shift=max(abs(a-b) for a,b in zip(runs[0]['ev'],runs[1]['ev']))))
    return result

def four():
    # all ordered turn/river cards; 2 choices per seat. No further aggression after flop.
    used=flop+sum(([h[:2],h[2:]] for h in holes[:4]),[])
    deck=[c for c in DECK if c not in used]
    deals=[flop+list(t) for t in it.permutations(deck,2)]
    assert len(deals)==1640
    profiles=list(it.product(range(2),repeat=4))
    @lru_cache(None)
    def value(bet,folds):
        return np.mean([play(4,b,bet,(0,0),full=True,folds=folds,passive=True)['net'] for b in deals],0)
    table=np.array([value(12*x[0],tuple(i for i in range(2,5) if x[0] and not x[i-1])) for x in profiles])
    gains=np.array([[max(0,table[i^(8>>s),s]-row[s]) for s in range(4)] for i,row in enumerate(table)])
    # prefer profiles with optimal responses even if initial check makes these unreachable
    idx=min(range(16),key=lambda i:(max(gains[i]),max(gains[i|8,1:])))
    return dict(profiles=profiles,policy='SB check/bet12, others fold/call if bet, then check down',ev=table.tolist(),gains=gains.tolist(),selected=idx,max_gain=float(max(gains[idx])),ordered=1640)

def squid():
    assert terminal(None) is None and utility([1],None,'solo_main') is None and utility([1],[1,2],None) is None
    moves={}
    # 3 opens to 60; 4..9 call, SB folds or calls, BB calls short.
    for choice in ('fold','call'):
        data=[]
        for b in boards(9,True,701,1024):
            r=play(9,b,60,pre=True,full=True,folds=(1,) if choice=='fold' else ())
            assert len(r['layers'][0]['eligible'])==(8 if choice=='fold' else 9)
            data.append((r['net'][0],r['layers'][0]['winners']))
        moves[choice]=data
    res=[]
    for missing,award in [([1,2],'equal'),([1,2],'solo_main'),([1,3],'solo_main'),([2,3],'solo_main')]:
        rows={}
        for choice,data in moves.items():
            rows[choice]=np.array([[v,utility(w,missing,award)[0]] for v,w in data])
        diff=rows['call']-rows['fold']
        c,f=diff.mean(0);total=diff.sum(1)
        res.append(dict(missing=missing,award=award,ev_relative_to_fold=dict(chips=c,squid=f,total=c+f),se=total.std(ddof=1)/32,
            chips_choice='call' if c>0 else 'fold',combined_choice='call' if c+f>0 else 'fold'))
    return res
def main():
    root.mkdir(exist_ok=True,parents=True)
    r=dict(scope='synthetic only',population=population(),four=four(),terminal=[terminal(i) for i in range(1,10)],squid=squid())
    print(r['four']['selected'],r['four']['max_gain'],[(v['ev_relative_to_fold']) for v in r['squid']])
    (root/'multi.json').write_text(json.dumps(r,indent=2),'utf8')
if __name__=='__main__':main()

