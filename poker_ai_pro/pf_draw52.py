"""Batch exact showdown, independent range sampling conditioned on physical deals."""
import numpy as np
from .g54.poker_math.cards import DECK
from .g54.poker_math.hand_masks import RANK_VALUES, STRAIGHT_HIGH
from .pf_ranges import COMBOS

_CARDS = np.array([[DECK.index(c) for c in pair] for pair in COMBOS], np.int32)
_BIT = np.array([1 << ((i%4)*13+i//4) for i in range(52)],np.uint64)
_PAIR = _BIT[_CARDS[:,0]] | _BIT[_CARDS[:,1]]
_INDEX = np.full((52,52),-1,np.int32)
_INDEX[_CARDS[:,0],_CARDS[:,1]] = np.arange(1326)
_INDEX = np.maximum(_INDEX,_INDEX.T)
_TOP = np.array([[sum(1 << (r-2) for r in row[:k]) for row in RANK_VALUES]
                 for k in (1,2,3,5)],np.int32)
_HIGH = np.array([m.bit_length() for m in range(8192)],np.int32)
_STR = np.array(STRAIGHT_HIGH,np.int32)
_UNIT = 1<<20
_FLUSH = np.array([0 if m.bit_count()<5 else
                   8*_UNIT+_STR[m] if _STR[m] else 5*_UNIT+_TOP[3,m]
                   for m in range(8192)],np.int32)


def _rank(mask):
    a,b,c,d = [((mask >> shift)&8191).astype(np.int32) for shift in (0,13,26,39)]
    ab,cd = a|b,c|d
    bits = ab|cd
    pair = (a&b)|(c&d)|(ab&cd)
    trip = (a&b&cd)|(c&d&ab)
    quad = a&b&c&d
    # Category in bits 20+, then ranks of sets, then kicker mask.
    top = _TOP[1,pair]
    result = np.where(pair==0, _TOP[3,bits],
                      np.where(pair==_TOP[0,pair],_UNIT+(_HIGH[pair]<<13)+_TOP[2,bits^pair],
                               2*_UNIT+(top<<4)+_HIGH[bits^top]))
    result = np.where(trip,3*_UNIT+(_HIGH[trip]<<13)+_TOP[1,bits^trip],result)
    result = np.where(_STR[bits],4*_UNIT+_STR[bits],result)
    other = pair ^ _TOP[0,trip]
    result = np.where((trip!=0)&(other!=0),6*_UNIT+(_HIGH[trip]<<4)+_HIGH[other],result)
    result = np.where(quad,7*_UNIT+(_HIGH[quad]<<4)+_HIGH[bits^quad],result)
    flush = _FLUSH[a]|_FLUSH[b]|_FLUSH[c]|_FLUSH[d]
    return np.maximum(result,flush)


def rank7(cards):
    cards = np.asarray(cards)
    if (cards.ndim!=2 or cards.shape[1]!=7 or cards.dtype.kind not in 'iu'
            or np.any(cards<0) or np.any(cards>=52)):
        raise ValueError('Expected rows of seven integer deck indices')
    mask = np.bitwise_or.reduce(_BIT[cards],axis=1)
    duplicate = (np.any(np.bitwise_count(mask)!=7) if hasattr(np,'bitwise_count')
                 else np.any(np.diff(np.sort(cards,axis=1),axis=1)==0))
    if duplicate:
        raise ValueError('Repeated card')
    return _rank(mask)


def _alias(weights, allowed):
    w = np.asarray(weights,dtype=float)
    if w.shape!=(1326,) or not np.isfinite(w).all() or (w<0).any():
        raise ValueError('Invalid combo weights')
    w = np.where(allowed,w,0.)
    if w.max()==0:
        raise ValueError('No available combos')
    if np.all(w[allowed]==w.max()):
        return None
    w /= w.max()
    w *= len(w)/w.sum()
    small = np.flatnonzero(w<1).tolist()
    large = np.flatnonzero(w>=1).tolist()
    alt = np.arange(len(w),dtype=np.int32)
    while small and large:
        i,j = small.pop(),large.pop()
        alt[i] = j
        w[j] -= 1-w[i]
        (small if w[j]<1 else large).append(j)
    w[small+large] = 1
    return w,alt


def _card(rng,used):
    out = rng.integers(52,size=len(used),dtype=np.int32)
    todo = np.flatnonzero(_BIT[out]&used)
    while len(todo):
        out[todo] = rng.integers(52,size=len(todo),dtype=np.int32)
        todo = todo[(_BIT[out[todo]]&used[todo])!=0]
    used |= _BIT[out]
    return out


def _block(rng,hero,aliases,n):
    indices = np.empty((n,len(aliases)),np.int32)
    used = np.full(n,hero,np.uint64)
    # Reject the whole weighted deal on collision. Conditional uniform seats
    # can be dealt last since the number of remaining cards is constant.
    pending = np.arange(n)
    for _ in range(512):
        occupied = np.full(len(pending),hero,np.uint64)
        valid = np.ones(len(pending),bool)
        for j,alias in enumerate(aliases):
            if alias is None:
                continue
            w,alt = alias
            i = rng.integers(1326,size=len(pending),dtype=np.int32)
            x = np.where(rng.random(len(i))<w[i],i,alt[i])
            indices[pending,j] = x
            valid &= (_PAIR[x]&occupied)==0
            occupied |= _PAIR[x]
        used[pending] = occupied
        pending = pending[~valid]
        if not len(pending):
            break
    if len(pending):
        raise ValueError('Joint range collision budget exhausted')
    for j,alias in enumerate(aliases):
        if alias is None:
            indices[:,j] = _INDEX[_card(rng,used),_card(rng,used)]
    board = np.zeros(n,np.uint64)
    for _ in range(5):
        board |= _BIT[_card(rng,used)]
    ranks = np.empty((n,len(aliases)+1),np.int32)
    ranks[:,0] = _rank(board|hero)
    for j in range(len(aliases)):
        ranks[:,j+1] = _rank(board|_PAIR[indices[:,j]])
    return indices,ranks


def sample(rng,hero_cards,weights,n):
    """Return opponent combo indices and ranks with hero in column zero."""
    if (len(hero_cards)!=2 or len(set(hero_cards))!=2 or not 1<=len(weights)<=8
            or not isinstance(n,(int,np.integer)) or n<1):
        raise ValueError('Invalid deal parameters')
    hero = _BIT[DECK.index(hero_cards[0])]|_BIT[DECK.index(hero_cards[1])]
    aliases = [_alias(w,(_PAIR&hero)==0) for w in weights]
    if n<=16384:
        return _block(rng,hero,aliases,n)
    indices = np.empty((n,len(weights)),np.int32)
    ranks = np.empty((n,len(weights)+1),np.int32)
    for start in range(0,n,16384):
        stop = min(n,start+16384)
        indices[start:stop],ranks[start:stop] = _block(rng,hero,aliases,stop-start)
    return indices,ranks
