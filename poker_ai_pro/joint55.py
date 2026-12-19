"""Independent product-range deals conditioned on all physical card conflicts."""
from functools import lru_cache
import numpy as np
from .pf_draw52 import _BIT, _CARDS, _INDEX, _PAIR, _card, _rank
from .g54.poker_math.cards import DECK, validate_cards


def _proposal(distributions):
    """First condition on up to ten highly contested cards.

    Group combos by the subset of these cards they occupy. The suffix
    partition function corrects the bias of naive seat-at-a-time sampling.
    Remaining conflicts are rejected at the level of the entire deal.
    """
    seats=list(distributions)
    traffic=np.zeros(52)
    for p in distributions.values():
        traffic+=np.bincount(_CARDS.ravel(),weights=p.repeat(2),minlength=52)
    hot=[int(i) for i in np.argsort(-traffic)[:10] if traffic[i]>.45]
    bits=np.zeros(52,dtype=int)
    bits[hot]=1<<np.arange(len(hot))
    subset=bits[_CARDS[:,0]]|bits[_CARDS[:,1]]
    groups=[]
    for p in distributions.values():
        block=[]
        for key in np.unique(subset[p>0]):
            ids=np.flatnonzero((subset==key)&(p>0))
            mass=p[ids].sum()
            block.append((int(key),np.log(mass),ids,p[ids]/mass))
        groups.append(block)

    @lru_cache(None)
    def suffix(i,used):
        if i==len(seats):
            return 0.
        return np.logaddexp.reduce([logp+suffix(i+1,used|key)
                                    for key,logp,_,_ in groups[i] if not used&key],
                                   initial=-np.inf)

    if not np.isfinite(suffix(0,0)):
        raise ValueError('Incompatible private ranges')

    @lru_cache(None)
    def options(i,used):
        return np.array([0. if used&key else
                         np.exp(logp+suffix(i+1,used|key)-suffix(i,used))
                         for key,logp,_,_ in groups[i]])

    def sample(rng,n):
        used=np.zeros(n,dtype=int)
        for i,seat in enumerate(seats):
            keys=np.empty(n,dtype=int)
            if len(groups[i])==1:
                keys.fill(0)
            else:
                for mask in np.unique(used):
                    rows=np.flatnonzero(used==mask)
                    keys[rows]=rng.choice(len(groups[i]),len(rows),p=options(i,int(mask)))
            hand=np.empty(n,dtype=np.int32)
            for j in np.unique(keys):
                key,_,ids,p=groups[i][j]
                rows=np.flatnonzero(keys==j)
                used[rows]|=key
                hand[rows]=rng.choice(ids,len(rows),p=p)
            yield seat,hand
    return sample,hot


def deal(board,weights,samples,seed,fixed=None):
    """Draw complete independent deals or fail explicitly on resource exhaustion.

    Fixed cards override weights. Every other array uses pf_ranges.COMBOS order.
    Returned boards preserve the visible prefix and simulated runout order.
    """
    board=tuple(board)
    fixed={s:tuple(h) for s,h in (fixed or {}).items()}
    seats=set(weights)|set(fixed)
    if (len(board) not in (0,3,4,5) or not 2<=len(seats)<=9
            or any(type(s)!=int or not 1<=s<=9 for s in seats)
            or any(len(h)!=2 for h in fixed.values())
            or type(samples)!=int or samples<1):
        raise ValueError('Invalid deal dimensions')
    known=validate_cards(board+tuple(c for h in fixed.values() for c in h))
    dead=np.bitwise_or.reduce(_BIT[[DECK.index(c) for c in known]],initial=np.uint64(0))
    allowed=(_PAIR&dead)==0
    holes={s:np.empty(samples,dtype=np.int32) for s in sorted(seats)}
    for s,(a,b) in fixed.items():
        holes[s].fill(_INDEX[DECK.index(a),DECK.index(b)])
    distributions={}
    uniform=[]
    for seat in sorted(seats-set(fixed)):
        p=np.asarray(weights[seat],float)
        if p.shape!=(1326,) or not np.isfinite(p).all() or (p<0).any():
            raise ValueError('Expected nonnegative finite combo weights')
        p=np.where(allowed,p,0.)
        if not p.max():
            raise ValueError('No available combos')
        if np.all(p[allowed]==p.max()):
            uniform.append(seat)
        else:
            support=p>0
            p/=p.max()
            p/=p.sum()
            if np.any(support & (p==0)):
                raise ValueError('Weight dynamic range exceeds numerical precision')
            distributions[seat]=p
    if distributions:
        ids=np.flatnonzero(np.any(list(distributions.values()),axis=0))
        if len(np.unique(_CARDS[ids]))<2*len(distributions):
            raise ValueError('Insufficient distinct cards across ranges')
    draw,hot=_proposal(distributions)
    rng=np.random.default_rng(seed)
    used=np.full(samples,dead,dtype=np.uint64)
    done=proposals=0
    budget=max(8192,2048*samples)
    while done<samples:
        n=min(max(samples-done,256 if proposals else 1),32768,budget-proposals)
        if n<=0:
            raise ValueError('Joint conflict budget exhausted, no biased fallback')
        occupied=np.full(n,dead,dtype=np.uint64)
        valid=np.ones(n,dtype=bool)
        hands=dict(draw(rng,n))
        for h in hands.values():
            valid&=(_PAIR[h]&occupied)==0
            occupied|=_PAIR[h]
        accepted=np.flatnonzero(valid)[:samples-done]
        stop=done+len(accepted)
        used[done:stop]=occupied[accepted]
        for seat,h in hands.items():
            holes[seat][done:stop]=h[accepted]
        proposals+=int(accepted[-1])+1 if stop==samples else n
        done=stop
    # Uniform seats have a constant number of valid completions for every row.
    for seat in uniform:
        holes[seat]=_INDEX[_card(rng,used),_card(rng,used)]
    boards=np.empty((samples,5),dtype=np.int32)
    for j in range(5):
        boards[:,j]=DECK.index(board[j]) if j<len(board) else _card(rng,used)
    public=np.bitwise_or.reduce(_BIT[boards],axis=1)
    ranks={s:_rank(public|_PAIR[hand]) for s,hand in holes.items()}
    return holes,boards,ranks,dict(method='subset_dp_joint_rejection',samples=samples,ess=samples,
                                   proposals=proposals,acceptance=samples/proposals,
                                   conditioned_cards=[DECK[i] for i in hot])


def equity(ranks):
    """Gross common-pot showdown shares before any split-pot eligibility rules."""
    a=np.stack(list(ranks.values()))
    if a.ndim!=2 or not a.shape[1] or not 2<=len(a)<=9 or not np.isfinite(a).all():
        raise ValueError('Invalid showdown vectors')
    best=a==a.max(axis=0)
    split=best/best.sum(axis=0)
    return {s:dict(share=float(y.mean()),se=float(y.std(ddof=1)/np.sqrt(len(y))) if len(y)>1 else None)
            for s,y in zip(ranks,split)}
