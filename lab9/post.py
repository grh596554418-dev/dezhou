"""Offline postflop studies. From project root: python -m lab9.post 3 --out report.json"""
import argparse
from collections import Counter
from itertools import combinations, accumulate
from pathlib import Path
import json
import math
import random
import numpy as np
from study51 import DECK, mask_rank, validate_cards, deal
from wide_features import describe, value, windows
import raise6

PCTS = (20,25,33,50,66,75,90,100,125,150,200)


def sizes(pot, stack, high=0, committed=0, increment=1, other=None, streets=3, reopened=True):
    """Integer chips. Pot includes all prior wagers, stack is behind, other is opponent street cap."""
    if min(pot, increment, streets) <= 0 or stack < 0 or not 0 <= committed <= high:
        raise ValueError("pot/stack/commitments")
    cap = committed + stack
    limit = min(cap, other) if other is not None else cap
    if not reopened or limit <= high:
        return {}
    called = pot + high - committed
    ratios = {str(p)+'%':p/100 for p in PCTS}
    ratios['geometric'] = ((1+2*(limit-high)/called)**(1/streets)-1)/2
    targets = {k:high+math.floor(called*f+.5) for k,f in ratios.items()}
    legal = {k:v for k,v in targets.items() if high+increment <= v < limit}
    if limit == cap or limit >= high+increment:
        legal['jam' if limit == cap else 'effective'] = limit
    return legal


def texture(board):
    validate_cards(board)
    if len(board) not in (3,4,5):
        raise ValueError("board length")
    ranks = Counter("23456789TJQKA".index(c[0])+2 for c in board)
    suits = Counter(c[1] for c in board)
    return dict(high=max(ranks), paired=max(ranks.values())>=2, trips=max(ranks.values())>=3,
                suit_counts=sorted(suits.values(),reverse=True), connected=max(len(w & ranks.keys()) for w in windows))


def traits(hand, board):
    f = describe(hand,board)
    rank = mask_rank((*hand,*board))
    counts = Counter(c[1] for c in (*hand,*board))
    hole = {c[1] for c in hand}
    ranks = lambda cards: {"23456789TJQKA".index(c[0])+2 for c in cards}
    backflush = len(board)==3 and any(counts[s]==3 for s in hole)
    backstraight = len(board)==3 and rank[0]<4 and any(
        len(w & ranks((*hand,*board)))==3 and len(w & ranks(board))<3 for w in windows)
    kickers = rank[{0:1,1:2,2:3,3:2,7:2}.get(rank[0],len(rank)):]
    return dict(rank=rank, pair=f[1], kickers=kickers, flush_draw=f[3],
                straight_draw_ranks=f[4], backdoor_flush=backflush, backdoor_straight=backstraight,
                ace_suit_block=f[5], strength=min(1,value(f)+.02*backflush+.01*backstraight+
                (.04*(kickers[0]-8)/6 if kickers and rank[0]==1 else 0)))


def normalize(weights, dead=()):
    keep = Counter()
    for h,w in weights.items():
        if len(validate_cards(h))!=2 or not math.isfinite(w) or w<0:
            raise ValueError("invalid weighted combo")
        if w and set(h).isdisjoint(dead):
            keep[tuple(sorted(h))]+=w
    total=sum(keep.values())
    if not total:
        raise ValueError("empty legal range")
    return {h:w/total for h,w in keep.items()}


def share(a,b):
    return float(a>b)+.5*(a==b)


def analyze(hand,board,hero_range,villain_range,pot=30,stack=100,call=0,samples=1024,seed=931):
    """Current nuts over all 2-card combos. Monte Carlo HU runouts. No rake here."""
    if samples<2 or pot<=0 or not 0<=call<=stack:
        raise ValueError("analysis parameters")
    hero=traits(hand,board)
    left=[c for c in DECK if c not in board]
    nuts=max(mask_rank((*h,*board)) for h in combinations(left,2))
    a,b=normalize(hero_range,board),normalize(villain_range,board)
    fixed=normalize(b,(*hand,*board))
    nut_mass=lambda r:sum(w for h,w in r.items() if mask_rank((*h,*board))==nuts)
    def blocks(predicate):
        group={h:w for h,w in b.items() if predicate(traits(h,board))}
        mass=sum(group.values())
        removed=sum(w for h,w in group.items() if not set(hand).isdisjoint(h))
        return dict(mass=mass,removed=removed,unblocked=mass-removed,
                    retained_fraction=(mass-removed)/mass if mass else None)
    rng=random.Random(seed)
    def sampler(r):
        keys=list(r)
        cum=list(accumulate(r.values()))
        return lambda:rng.choices(keys,cum_weights=cum)[0]
    pick_a,pick_b,pick_fixed=map(sampler,(a,b,fixed))
    def river(h,v):
        used=set((*h,*v))
        end=(*board,*rng.sample([c for c in left if c not in used],5-len(board)))
        return mask_rank((*h,*end)),mask_rank((*v,*end))
    eq=[]; point=[]; positive=[]; negative=[]
    future=min(stack-call,(pot+call)*.5)
    for _ in range(samples):
        for attempt in range(10000):
            h,v=pick_a(),pick_b()
            if set(h).isdisjoint(v):
                break
        else:
            raise ValueError("insufficient compatible range mass")
        eq.append(share(*river(h,v)))
        v=pick_fixed()
        x,y=river(hand,v)
        point.append(share(x,y))
        # One matched half-pot river wager when both sides have at least a pair.
        extra=future if len(board)<5 and min(x[0],y[0])>=1 else 0
        positive.append(extra*(x>y))
        negative.append(extra*(x<y))
    base=np.mean(point)*(pot+call)
    gain=np.mean(positive)-np.mean(negative)
    return dict(board=board,hand=hand,texture=texture(board),traits=hero,nuts=nuts,
        hero_nuts=nut_mass(a),villain_nuts=nut_mass(b),nut_advantage=nut_mass(a)-nut_mass(b),
        range_equity=np.mean(eq),range_se=np.std(eq,ddof=1)/math.sqrt(samples),
        range_advantage=2*np.mean(eq)-1,hand_equity=np.mean(point),
        blocked_value=blocks(lambda t:t['rank'][0]>=2),blocked_draws=blocks(lambda t:t['flush_draw'] or t['straight_draw_ranks']),
        unblocked_bluff_pool=blocks(lambda t:t['rank'][0]==0),
        implied_gain=np.mean(positive),reverse_implied_cost=np.mean(negative),
        realization=(base+gain)/base if base else None,call_ev=base-call+gain,
        future_model="No rake. Matched half pot capped at stack on river if both pair+, no future wager when already river.",
        samples=samples,seed=seed)


def stage3(samples):
    hands=[('As','Ks'),('Ad','Kc'),('Qd','Qc'),('5s','6s'),('Jh','9h'),('7d','7c'),('Ah','3c'),('Td','Jd')]
    a=dict(zip(hands,[7,6,4,1,1,1,2,3]))
    b=dict(zip(hands,[1,1,1,6,6,6,2,2]))
    boards=['Qs 7s 2d','Ac 8h 4d','Ts 9s 8s','7h 7s Kh 2s','2h 3d 4s 5d 6c']
    reports=[analyze(hands[0],d.split(),a,b,call=6,samples=samples) for d in boards]
    grid=sizes(100,500)
    assert all(grid[f'{p}%']==p for p in PCTS)
    assert sizes(100,12,10,0,8)=={'jam':12}
    assert sizes(100,12,10,0,8,reopened=False)=={}
    assert sizes(100,100,10,0,8,other=15)=={}
    assert sizes(100,500,20,5,10)['100%']==135
    assert reports[0]['traits']['flush_draw'] and reports[1]['traits']['pair']=='top'
    assert reports[-1]['implied_gain']==reports[-1]['reverse_implied_cost']==0
    assert traits(['As','Ks'],'Qs 7h 2d'.split())['backdoor_flush']
    assert traits(['As','Ks'],'Ac 7h 2d'.split())['kickers'][0]==13
    return dict(ranges=[{''.join(h):w for h,w in r.items()} for r in (a,b)],cases=reports,sizes=grid)


def prepare_multi(n,samples,seed):
    rows,scores,coverage=deal(n,samples,seed)
    x=np.zeros((3,samples,n))
    dry=np.zeros_like(x,dtype=bool)
    for j,(hands,board) in enumerate(rows):
        for t in range(3):
            visible=board[:3+t]
            public=texture(visible)
            dry[t,j]=not public['paired'] and public['suit_counts'][0]<3 and public['connected']<3
            for i,(_,h) in enumerate(hands):
                x[t,j,i]=traits(h,visible)['strength']
    return (x,dry),scores,coverage


def stage4(samples):
    records=[]
    for n in range(3,10):
        seed=9400+n
        x,s,c=prepare_multi(n,samples,seed)
        policies=[3]*n
        changes=[]
        for sweep in range(2):
            for i in (range(n) if sweep==0 else reversed(range(n))):
                scores=raise6.trials(x,s,policies,i,len(raise6.plans)).mean(1)
                best=int(scores.argmax())
                changes.append(dict(seat=i,old=policies[i],new=best,delta=scores[best]-scores[policies[i]]))
                policies[i]=best
        x,s,c=prepare_multi(n,samples,seed+100)
        result,counts,logs,layers=raise6.sim(x,s,policies,detail=True)
        ctrl=raise6.sim(x,s,[3]*n)[0]
        assert np.all(counts[:,0]>0) and np.isfinite(result).all()
        gaps=[]
        for i in range(n):
            gains=raise6.trials(x,s,policies,i,len(raise6.plans))-result[:,i]
            assert np.allclose(gains[policies[i]],0)
            j=int(gains.mean(1).argmax())
            gaps.append(dict(seat=i,alternative=j,gain=gains[j].mean(),se=gains[j].std(ddof=1)/samples**.5))
        records.append(dict(n=n,train_seed=seed,test_seed=seed+100,samples_each=samples,changes=changes,
            policy=policies,ev=result.mean(0).tolist(),control_ev=ctrl.mean(0).tolist(),counts=counts.tolist(),
            best_in_sample_deviations=gaps,trace_first=raise6.trace(logs,layers,0),
            combos_seen=[r['physical'] for r in c['seats']]))
        print('tested',n,policies,flush=True)
    return dict(results=records,plans=raise6.plans.tolist(),
        assumptions="raise6.sim, threshold family, two sequential response sweeps, max 3 aggressive actions/street; 6 chips/BB, initial pot 9n, stack 174. No Nash claim. Test deviations selected on test sample, SE before selection.",
        counts="actions, checked_facing_bet, then_fold, then_call, then_raise, first_raise, second_raise")


def update(weights,board,action,fraction=0):
    """Bayesian factor update for one seat. Joint card exclusion occurs at chance nodes."""
    prior=normalize(weights,board)
    if action=='reveal':
        return prior
    if action not in ('check','bet','fold','call','raise') or fraction<0:
        raise ValueError("action")
    posterior={}
    for h,p in prior.items():
        t=traits(h,board)
        strength=t['strength']
        bluff=.09*t['ace_suit_block']+.05*t['backdoor_flush']
        def sigmoid(z):
            return 1/(1+math.exp(-max(-30,min(z,30))))
        bet=sigmoid(6*(strength+bluff-.52))
        small=sigmoid(5*(.70-strength-bluff))
        defend=sigmoid(8*(strength-.25-.6*fraction/(1+fraction)))
        r=sigmoid(9*(strength+bluff-.83))
        likelihood={'check':1-bet,'bet':bet*(small if fraction<=.5 else 1-small),
                    'fold':1-defend,'call':defend*(1-r),'raise':defend*r}[action]
        posterior[h]=p*likelihood
    return normalize(posterior)


class River:
    """Heads up, first player checks through or bets, second player calls or folds."""
    root=()
    def __init__(self,board,ranges,pot,stack):
        self.board=board
        self.pot=pot
        self.bets={str(v):v for v in sorted(set(sizes(pot,stack,streets=1).values()))}
        a,b=[normalize(r,board) for r in ranges]
        joint={(h,v):p*q for h,p in a.items() for v,q in b.items() if set(h).isdisjoint(v)}
        self.probs={pair:w/sum(joint.values()) for pair,w in joint.items()}
        self.ranks={h:mask_rank((*h,*board)) for h in set(a)|set(b)}

    def player(self,s):
        return -1 if not s else 0 if len(s)==1 else 1 if len(s)==2 and s[1]!='check' else -2

    def actions(self,s):
        return ('check',*self.bets) if len(s)==1 else ('fold','call')

    def info(self,s):
        i=self.player(s)
        return '|'.join([str(i),''.join(s[0][i]),*s[1:]])

    def chance(self,s):
        return self.probs.items()

    def child(self,s,a):
        return (*s,a)

    def utility(self,s):
        if s[-1]=='fold':
            return self.pot/2
        h,v=s[0]
        return (2*share(self.ranks[h],self.ranks[v])-1)*(self.pot/2+self.bets.get(s[1],0))


def replay(board,priors,events):
    current=list(priors)
    snapshots=[]
    for street,seat,action,ratio in events:
        visible=board[:street]
        current=[update(r,visible,action if i==seat else 'reveal',ratio) for i,r in enumerate(current)]
        snapshots.append([{' '.join(h):p for h,p in r.items()} for r in current])
    return current,snapshots


def stage5(samples):
    from .solver import Solver
    board='Qs 7s 2d 4h 9c'.split()
    priors=[{tuple(h.split()):1 for h in row} for row in [
        ['As Ks','Ah Qd','Qh Qc','6d 5d','9d 9h','Ac 7c','7h 7d'],
        ['As Ks','Kh Kd','7c 7d','Qh Jd','Ts Js','Ad 2s','8h 8d']]]
    first=[(3,0,'bet',.5),(3,1,'call',.5),(4,0,'check',0),(4,1,'check',0)]
    second=[(3,0,'check',0),(3,1,'check',0),(4,0,'bet',.5),(4,1,'call',.5)]
    outputs=[]
    for route in (first,second):
        events=route+[(5,None,'reveal',0)]
        final,snaps=replay(board,priors,events)
        for i in (3,4):
            alternate=board[:i]+['Ah','Ks'][:5-i]
            assert replay(alternate,priors,events)[1][:2*(i-2)]==snaps[:2*(i-2)]
        game=River(board,final,40,100)
        solver=Solver(game).train(samples)
        outputs.append(dict(events=events,posteriors=snaps,policy=solver.policy(),metrics=solver.evaluate()))
    distances=[sum(abs(p-outputs[1]['posteriors'][-1][i][h]) for h,p in r.items())/2
               for i,r in enumerate(outputs[0]['posteriors'][-1])]
    assert min(distances)>1e-4
    diff=max(abs(p-outputs[1]['policy'][key][a]) for key,row in outputs[0]['policy'].items() for a,p in row.items())
    assert diff>1e-5
    return dict(board=board,initial_pot=20,river_pot=40,remaining=100,iterations=samples,routes=outputs,
        total_variation=distances,max_policy_delta=diff,changed_turn_and_river_prefix_invariance=True,
        assumptions="Uniform listed priors. Heuristic likelihoods, small/large bet buckets, independent seat factors until compatible joint chance on river. CFR+ river check-through or bet/fold/call only, no rake, zero-sum half-pot baseline.")


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',type=int,choices=[3,4,5])
    parser.add_argument('--samples',type=int,default=256)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    if args.samples<2:
        parser.error('need at least 2 samples')
    data={3:stage3,4:stage4,5:stage5}[args.stage](args.samples)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(data,allow_nan=False,indent=2),'utf8')
    print('PASS',args.stage,args.out)
