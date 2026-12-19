"""Offline finite HU sequence game. Uniform private ranges, no fees or squid.

Hero acts after a check. A first-street check-raise can face a jam. Each
later street is checked to hero, who checks or bets half-pot (stack capped).
Public chance is a conditional two-card abstraction, not a full deck solve.
"""
from functools import lru_cache
from math import isfinite
import random
import json
from pathlib import Path
import numpy as np
from .g54.poker_math.cards import DECK, validate_cards, best_rank


@lru_cache(1)
def _priors():
    return json.loads(Path(__file__).with_name('deep_cal54.json').read_bytes())['cells']


def lookup(street, spr):
    """Offline training means; nearest sampled SPR (ties toward lower SPR).

    Rebuild with python -B calibrate_deep54.py using SciPy. Lookup itself
    needs no LP solver. Ratios describe equilibrium paths, not specific hands.
    """
    if street not in ('flop','turn','river') or not isfinite(spr) or spr<0:
        raise ValueError('Invalid street or SPR')
    cell=min((c for c in _priors() if c['street']==street),
             key=lambda c:(abs(spr-c['spr']),c['spr']))
    return dict(cell,requested_spr=spr)


class _Flow:
    def __init__(self, n):
        self.n=n
        self.size=1
        self.rows=[0]
        self.cols=[0]
        self.data=[1]
        self.constraints=1

    def branch(self, parent, count):
        # One information set per private hand for this public action path.
        rows=np.arange(self.constraints,self.constraints+self.n)
        self.constraints+=self.n
        self.rows.extend(rows)
        self.cols.extend(parent)
        self.data.extend([-1]*self.n)
        result=[]
        for _ in range(count):
            ids=np.arange(self.size,self.size+self.n)
            self.size+=self.n
            self.rows.extend(rows)
            self.cols.extend(ids)
            self.data.extend([1]*self.n)
            result.append(ids)
        return result

    def matrix(self):
        from scipy.sparse import coo_matrix
        return coo_matrix((self.data,(self.rows,self.cols)),
                          shape=(self.constraints,self.size)).tocsr()


def solve(spot):
    """Return BB payoffs conditional on private hands, plus best-response gap."""
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix, hstack
    board=tuple(spot['board'])
    left,right=([tuple(h) for h in spot[k]] for k in ('hero','villain'))
    pot,cap=spot['pot_bb'],spot['effective_bb']
    bets=list(spot['bets_bb'])
    if (len(board) not in (3,4,5) or not bets or sorted(set(bets))!=bets or
            not all(isfinite(x) and x>0 for x in [pot,cap,*bets]) or max(bets)>cap):
        raise ValueError('Invalid public parameters')
    for side in (left,right):
        if not side or len(set(map(frozenset,side)))!=len(side):
            raise ValueError('Empty or duplicate range')
        for h in side:
            validate_cards(board+h)
            if len(h)!=2:
                raise ValueError('Need two private cards')
    joint=np.array([[float(set(h).isdisjoint(v)) for v in right] for h in left])
    if not joint.sum(0).all() or not joint.sum(1).all():
        raise ValueError('Unreachable hand')
    joint/=joint.sum()
    marginal=joint.sum(1)
    m,n=joint.shape
    flows=[_Flow(m),_Flow(n)]
    row,col,values=[],[],[]
    leaves=[]
    chance={}
    # Deal one card always compatible with both ranges and one public
    # alternative. Reweight locally for blockers, never condition on a later card.
    reserved=set().union(*left,*right)
    @lru_cache(None)
    def deal(shown):
        cards=[c for c in DECK if c not in shown]
        random.Random('deep54'+''.join(shown)).shuffle(cards)
        free=[c for c in cards if c not in reserved]
        if len(free)<5-len(shown):
            raise ValueError('Not enough shared public representatives')
        a=free[0]
        b=next(c for c in cards if c!=a)
        chance[' '.join(shown)]=[a,b]
        ok=np.array([[b not in h and b not in v for v in right] for h in left])
        return ((a,1-.5*ok),(b,.5*ok))

    @lru_cache(None)
    def showdown(shown):
        def rank(h):
            return best_rank(shown+h) if set(shown).isdisjoint(h) else ()
        return np.array([[float(x>y)+.5*(x==y) for y in map(rank,right)]
                         for x in map(rank,left)])

    def terminal(seq,prob,pay,mark,root,won=None):
        reward=prob*pay
        i,j=np.nonzero(reward)
        row.extend(seq[0][i])
        col.extend(seq[1][j])
        values.extend(reward[i,j])
        leaves.append((seq,prob,pay,mark,root,won))

    def branch(seq,player,count):
        for ids in flows[player].branch(seq[player],count):
            yield (seq[0],ids) if player else (ids,seq[1])

    def advance(seq,shown,prob,paid,mark,root):
        if len(shown)==5:
            wins=showdown(shown)
            terminal(seq,prob,(pot+2*paid)*wins-paid,mark,root,wins)
            return
        for card,mult in deal(shown):
            public=shown+(card,)
            p=prob*mult
            if paid==cap:
                advance(seq,public,p,paid,mark,root)
                continue
            check,bet=branch(seq,0,2)
            advance(check,public,p,paid,mark,root)
            target=min(cap,paid+.5*(pot+2*paid))
            fold,call=branch(bet,1,2)
            terminal(fold,p,pot+paid,mark,root,public)
            advance(call,public,p,target,mark,root)

    roots=list(branch((np.zeros(m,int),np.zeros(n,int)),0,len(bets)+1))
    advance(roots[0],board,joint,0,0,0)
    for idx,bet in enumerate(bets,1):
        fold,call,*raised=branch(roots[idx],1,2+int(bet<cap))
        terminal(fold,joint,pot,None,idx)
        advance(call,board,joint,bet,bet,idx)
        if raised:
            target=min(cap,3*bet)
            fold,call,*jam=branch(raised[0],0,2+int(target<cap))
            terminal(fold,joint,-bet,None,idx)
            advance(call,board,joint,target,target,idx)
            if jam:
                fold,call=branch(jam[0],1,2)
                terminal(fold,joint,pot+target,None,idx)
                advance(call,board,joint,cap,cap,idx)
    E,F=[f.matrix() for f in flows]
    A=coo_matrix((values,(row,col)),shape=(E.shape[1],F.shape[1])).tocsr()
    def unit(k):
        v=np.zeros(k)
        v[0]=1
        return v
    result=linprog(np.r_[np.zeros(E.shape[1]),-unit(F.shape[0])],
        A_ub=hstack([-A.T,F.T]),b_ub=np.zeros(F.shape[1]),
        A_eq=hstack([E,coo_matrix((E.shape[0],F.shape[0]))]),b_eq=unit(E.shape[0]),
        bounds=[(0,None)]*E.shape[1]+[(None,None)]*F.shape[0],method='highs')
    if not result.success:
        raise ArithmeticError(result.message)
    x=result.x[:E.shape[1]]
    y=-result.ineqlin.marginals
    def best(flow,rewards):
        # Fold terminal values back through the realization constraints.
        for i in range(flow.shape[0]-1,0,-1):
            lo,hi=flow.indptr[i:i+2]
            ids=flow.indices[lo:hi]
            rewards[ids[0]]+=max(rewards[ids[1:]])
        return rewards[0]
    u=A@y
    # Preserve the root action values before the root constraints collapse.
    value=best(E,u)
    gap=value+best(F,-(A.T@x))
    if (abs(gap)>1e-6 or np.max(abs(F@y-unit(F.shape[0])))>1e-6 or
            np.max(abs(E@x-unit(E.shape[0])))>1e-6):
        raise ArithmeticError('Sequence-flow residual too large')
    # A fold on a later street has no final board. Price its checkdown
    # counterfactual by integrating all remaining public representatives.
    @lru_cache(None)
    def equity(shown):
        if len(shown)==5:
            return showdown(shown)
        return sum(mult*equity(shown+(card,)) for card,mult in deal(shown))
    # Diagnostic of the equilibrium path only, in BB.
    gain=loss=real=base=0.
    for seq,prob,pay,mark,idx,won in leaves:
        mass=prob*x[seq[0],None]*y[seq[1]][None,:]
        if mark is None:
            continue
        fair=(pot+2*mark)*(equity(won) if isinstance(won,tuple) else won)
        diff=pay+mark-fair
        gain+=float((mass*np.maximum(diff,0)).sum())
        loss+=float((mass*np.maximum(-diff,0)).sum())
        real+=float((mass*(pay+mark)).sum())
        base+=float((mass*fair).sum())
    return dict(value_bb=float(-result.fun),gap_bb=float(max(gap,0)),
                actions=['check',*bets],hero_policy=x[np.array([s[0] for s in roots])].T.tolist(),
                hero_action_ev_bb=(u[np.array([s[0] for s in roots])].T/marginal[:,None]).tolist(),
                future_upside_bb=gain,future_downside_bb=loss,
                realization=real/base if base>0 else None,chance_cards=chance,
                nodes=E.shape[0]+F.shape[0]-2,scope='HU checked to hero, 3x check-raise, jam, future half-pot, no fees or squid')
