"""Single-street heads-up benchmarks. Rebuild via python -m poker_ai_pro.post_ref53.

Uniform private combinations conditional on card compatibility. Hero checks
back or bets, villain folds or calls. No rake, future wagers, or squid value.
The pot already belongs to the game. Hero payoffs are incremental BB.
"""
from itertools import combinations
import json
from pathlib import Path
import numpy as np
from .pf_draw52 import rank7
from .g54.poker_math.cards import DECK,validate_cards

FILE=Path(__file__).with_suffix('.json')


def library():
    return json.loads(FILE.read_bytes())


def cases():
    for name,board in (
        ('dry','As 7h 2c 9s Kd'),
        ('connected','Jh Th 8c Qc 9h'),
        ('paired','6d 6s Kc 3c 6h')):
        for n,street in enumerate(('flop','turn','river'),3):
            shown=board.split()[:n]
            def available(text):
                hands=[[pair[:2],pair[2:]] for pair in text.split()]
                return [h for h in hands if not set(h).intersection(shown)]
            yield dict(id=street+'_'+name,street=street,board=shown,
                       hero=available('AcAd KhKs AhQh QdJs Tc9c 8h7s 6c5c 5d4d 2h2s AhJc'),
                       villain=available('AcQs KdKh KsTs Qh9h JcJd 9c8s 7s7d 6c4c 5h4h 3s2s'),
                       pot_bb=12,bets_bb=[4,9,18],effective_bb=40)


def _deals(spot):
    board=tuple(spot['board'])
    if len(board) not in (3,4,5):
        raise ValueError('Expected flop, turn or river')
    for side in ('hero','villain'):
        seen=set()
        for hand in spot[side]:
            validate_cards((*board,*hand))
            if len(hand)!=2 or frozenset(hand) in seen:
                raise ValueError('Bad private combination')
            seen.add(frozenset(hand))
    eq=np.zeros((len(spot['hero']),len(spot['villain'])))
    joint=np.zeros_like(eq)
    for i,h in enumerate(spot['hero']):
        for j,v in enumerate(spot['villain']):
            if set(h).intersection(v):
                continue
            dead=set((*board,*h,*v))
            free=[k for k,c in enumerate(DECK) if c not in dead]
            runouts=np.asarray(list(combinations(free,5-len(board))),dtype=int)
            def showdown(pair):
                known=[DECK.index(c) for c in (*board,*pair)]
                return rank7(np.column_stack((np.broadcast_to(known,(len(runouts),len(known))),runouts)))
            a,b=showdown(h),showdown(v)
            eq[i,j]=np.mean((a>b)+.5*(a==b))
            joint[i,j]=1
    if not joint.any() or not joint.any(axis=0).all() or not joint.any(axis=1).all():
        raise ValueError('Empty conditioned range')
    return eq,joint/joint.sum()


def coefficients(spot):
    """Base H x A and call delta H x A x V, including joint probabilities.

    Action 0 is check. A villain holding j controls its own call probability
    for each observed bet, irrespective of hero's hidden hand.
    """
    eq,joint=_deals(spot)
    pot=spot['pot_bb']
    bets=spot['bets_bb']
    if not (np.isfinite(pot) and pot>0 and bets and list(bets)==sorted(set(bets))
            and all(np.isfinite(x) and 0<x<=spot['effective_bb'] for x in bets)):
        raise ValueError('Invalid pot or bet sizes')
    base=np.repeat(pot*joint.sum(axis=1,keepdims=True),len(bets)+1,axis=1)
    base[:,0]=pot*(joint*eq).sum(axis=1)
    delta=np.zeros((*base.shape,joint.shape[1]))
    for a,b in enumerate(bets,1):
        delta[:,a,:]=joint*((pot+2*b)*eq-b-pot)
    return base,delta


def solve(spot,limit=20000,tolerance=.001):
    base,delta=coefficients(spot)
    change=delta[:,1:,:]
    def check(x,y):
        action=base.copy()
        action[:,1:]+=np.einsum('hav,va->ha',change,y)
        response=np.einsum('ha,hav->va',x[:,1:],change)
        lo=(x*base).sum()+np.minimum(0,response).sum()
        hi=action.max(axis=1).sum()
        return action,response,lo,hi
    def policy(regret):
        norm=regret.sum(axis=-1,keepdims=True)
        return np.divide(regret,norm,out=np.full_like(regret,1/regret.shape[-1]),where=norm>0)
    rx=np.zeros_like(base)
    ry=np.zeros((delta.shape[2],change.shape[1],2))
    sx,sy=np.zeros_like(rx),np.zeros_like(ry[:,:,1])
    for t in range(1,limit+1):
        x,y=policy(rx),policy(ry)[:,:,1]
        action,response,_,_=check(x,y)
        rx+=action-(action*x).sum(axis=1,keepdims=True)
        ry[:,:,0]+=y*response
        ry[:,:,1]-=(1-y)*response
        np.maximum(rx,0,out=rx)
        np.maximum(ry,0,out=ry)
        sx+=t*x
        sy+=t*y
        if t%250==0 or t==limit:
            total=t*(t+1)/2
            xx,yy=sx/total,sy/total
            action,_,lo,hi=check(xx,yy)
            if hi-lo<=tolerance:
                break
    if hi-lo>tolerance:
        raise ArithmeticError(f'Unresolved gap {hi-lo} BB')
    reach=base[:,1:2]/spot['pot_bb']
    return dict(spot,hero_policy=xx.tolist(),call_policy=yy.tolist(),
                hero_action_ev_bb=(action/reach).tolist(),hero_prior=reach.ravel().tolist(),
                gap_bb=float(hi-lo),value_bb=float((action*xx).sum()),iterations=t,
                lower_bb=float(lo),upper_bb=float(hi),method='linear-weighted RM+',
                scope='HU check back or bet, call or fold, check down, no rake or squid')


if __name__=='__main__':
    result=[solve(s) for s in cases()]
    FILE.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
    print([(s['id'],s['iterations'],s['gap_bb']) for s in result])
