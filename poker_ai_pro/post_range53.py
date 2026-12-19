"""Offline, board-local range estimates. Pairwise comparisons ignore actual holes."""
from collections import Counter, defaultdict
from functools import lru_cache
import numpy as np
from .pf_ranges import COMBOS
from .pf_cal52 import scores
from .pf_draw52 import rank7
from .g54.poker_math.cards import DECK, validate_cards
from .g54.poker_math.hand_masks import mask_rank
from .seat_rules import positions_by_seat

_IDS=np.array([[DECK.index(c) for c in pair] for pair in COMBOS])
_BLOCK=(1<<_IDS[:,0]) | (1<<_IDS[:,1])
_STREETS={'preflop':0,'flop':3,'turn':4,'river':5}
_N=8192


@lru_cache(192)
def _features(board):
    """Rank percentiles vs legal uniform combos, plus live four-to-a-draw potential."""
    occupied=set(board)
    valid=np.array([not occupied.intersection(c) for c in COMBOS])
    keys=[mask_rank(board+c) if ok else (-1,) for c,ok in zip(COMBOS,valid)]
    counts=Counter(keys)
    del counts[(-1,)]
    before=0
    percent={(-1,):0.}
    for key in sorted(counts):
        percent[key]=(before+.5*counts[key])/valid.sum()
        before+=counts[key]
    made=np.array([percent[k] for k in keys])
    best=max(counts)
    nuts=np.array([k==best for k in keys])
    draw=np.zeros(len(keys))
    if len(board)<5:
        ranks=[set(range(i,i+5)) for i in range(9)]+[{12,0,1,2,3}]
        for i in np.flatnonzero(valid):
            suits=Counter(c[1] for c in board+COMBOS[i])
            if keys[i][0]<5 and any(suits[c[1]]==4 for c in COMBOS[i]):
                draw[i]+=.18
            if keys[i][0]<4:
                both={DECK.index(c)//4 for c in board+COMBOS[i]}
                hole=set(_IDS[i]//4)-{DECK.index(c)//4 for c in board}
                outs=set()
                for window in ranks:
                    if len(window-both)==1 and window&hole:
                        outs.update(window-both)
                draw[i]+=.08*min(len(outs),2)
    return valid,made,nuts,draw


def _compare(board,x,y):
    """Condition independent ranges jointly on disjoint holes."""
    valid,made,nuts,_=_features(board)
    def mass(w):
        conflict=np.bincount(_IDS.ravel(),weights=w.repeat(2),minlength=52)
        return np.maximum(0,w.sum()-conflict[_IDS].sum(axis=1)+w)
    a,b=x*mass(y),y*mass(x)
    if min(a.sum(),b.sum())<=0:
        raise ValueError('No compatible joint ranges')
    hn,on=float(a[nuts].sum()/a.sum()),float(b[nuts].sum()/b.sum())
    if len(board)==5:
        # Iterate rank blocks and subtract the mass sharing either hole.
        ix=np.flatnonzero(valid)
        score=0.
        for idx in ix:
            ok=(_BLOCK[ix]&_BLOCK[idx])==0
            score+=x[idx]*np.dot(y[ix],ok*((made[ix]<made[idx])+.5*(made[ix]==made[idx])))
        eq=float(score/a.sum())
        se=0.
    else:
        rng=np.random.default_rng(5301)
        left,right=np.empty(_N,int),np.empty(_N,int)
        todo=np.arange(_N)
        for _ in range(128):
            left[todo]=rng.choice(len(x),size=len(todo),p=x/x.sum())
            right[todo]=rng.choice(len(y),size=len(todo),p=y/y.sum())
            todo=todo[(_BLOCK[left[todo]]&_BLOCK[right[todo]])!=0]
            if not len(todo):
                break
        if len(todo):
            raise ValueError('Unable to sample disjoint ranges')
        used=_BLOCK[left]|_BLOCK[right]|sum(1<<DECK.index(c) for c in board)
        run=np.empty((_N,5),int)
        run[:,:len(board)]=[DECK.index(c) for c in board]
        for i in range(len(board),5):
            todo=np.arange(_N)
            while len(todo):
                run[todo,i]=rng.integers(52,size=len(todo))
                todo=todo[(used[todo]&(1<<run[todo,i]))!=0]
            used|=1<<run[:,i]
        l=rank7(np.column_stack((_IDS[left],run)))
        r=rank7(np.column_stack((_IDS[right],run)))
        data=(l>r)+.5*(l==r)
        eq,se=float(data.mean()),float(data.std(ddof=1)/np.sqrt(_N))
    return dict(hero_equity=eq,opponent_equity=1-eq,range_advantage=2*eq-1,
                hero_nuts=hn,opponent_nuts=on,nut_advantage=hn-on,
                mc_se=se,draws=0 if len(board)==5 else _N)


def ranges(bound):
    """Use only the verified prefix, reconstruct pot and sizes from net increments."""
    board=tuple(validate_cards(bound.state.visible_cards))
    if len(board)<3 or len(board)!=_STREETS[bound.state.street]:
        raise ValueError('Expected a visible postflop board')
    ledger=bound.ledger
    hero=bound.hero_seat
    active=sorted(bound.snapshot.active)
    if hero not in active or len(active)<2:
        raise ValueError('Missing active ranges')
    ring=bound.provenance['legal_rule_profile']['clockwise_dealt_seats']
    pos=positions_by_seat(bound.state.dealer,ledger.dealt,ring=ring,heads_up_button='SB')
    starts=dict(bound.snapshot.starting_stacks)
    bb=ledger.big_blind
    caps={s:starts[s]-v for s,v in ledger.balances('ante').items()}
    hist=defaultdict(list)
    updates=defaultdict(list)
    current='preflop'
    paid=Counter()
    pot=0
    for e in ledger.entries:
        if not _STREETS[current]<=_STREETS[e.street]<=len(board):
            raise ValueError('Out-of-order or future action')
        if current!=e.street:
            current=e.street
            paid.clear()
        s=e.seat
        high=max(paid.values(),default=0)
        delta=-e.amount if e.kind=='refund' else e.amount
        if e.kind!='ante':
            paid[s]+=delta
        if e.kind in ('check','wager'):
            if e.kind=='check':
                kind='check'
            elif paid[s]<=high:
                kind='limp' if current=='preflop' and high==bb else 'call'
            else:
                kind='raise' if high else 'bet'
                if current=='preflop':
                    kind='allin' if paid[s]==caps[s] else ('reraise' if high>bb else 'raise')
            if current=='preflop':
                hist[s].append((kind,paid[s]/bb))
            else:
                updates[s].append((current,kind,delta,pot))
        pot+=delta
    valid,_,_,_=_features(board)
    report=dict(seats={},comparisons={},prior='v52 calibrated HU transfer',
                assumptions='Pairwise conditional ranges. Heuristic likelihoods. Current absolute nuts.')
    weights={}
    for s in active:
        depth=min(caps[s],max(c for seat,c in caps.items() if seat!=s))/bb
        w,_=scores(depth,pos[s],tuple(hist[s]))
        trace=[]
        for street,kind,amount,before in updates[s]:
            visible=board[:_STREETS[street]]
            legal,made,_,draw=_features(visible)
            size=amount/max(1,before)
            threshold=.63+.08*np.log1p(size)-.04*(pos[s]=='BTN')
            value=1/(1+np.exp((threshold-made)/.10))
            attack=np.clip(.045+.68*value+.65*draw,.01,.95)
            if kind=='check':
                factor=1-attack
            elif kind=='call':
                factor=(.02+.95/(1+np.exp((threshold-.18-made-draw)/.10)))*(1-.65*attack)
            else:
                factor=attack*(.12+.88*value) if kind=='raise' else attack
            trace.append(dict(street=street,board=visible,kind=kind,amount=amount,
                              pot_before=before,mean_likelihood=float(np.average(factor,weights=w*legal))))
            w=w*factor
            w/=w.max()
        w=valid*np.maximum(1e-120,w)
        w/=w.max()
        weights[s]=w
        report['seats'][s]=dict(position=pos[s],effective_bb=depth,preflop=hist[s],
                                actions=trace,effective_combos=float(w.sum()**2/np.dot(w,w)))
    report['comparisons']={s:_compare(board,weights[hero],weights[s]) for s in active if s!=hero}
    return weights,report
