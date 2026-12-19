"""Independent weighted river enumeration + HU fixed-strategy action EV comparison."""
from pathlib import Path
from itertools import product
from math import prod
from random import Random
import json
import numpy as np
from poker_ai_pro.pf_ranges import COMBOS
from poker_ai_pro.joint55 import deal,equity
from poker_ai_pro.g54.poker_math.cards import DECK,reference_rank
from poker_ai_pro.model54 import estimate
from poker_ai_pro.cases54 import cases

IDX={frozenset(p):i for i,p in enumerate(COMBOS)}
def vector(hands,weights=None):
    v=np.zeros(1326)
    for p,w in zip(hands,weights if weights is not None else [1]*len(hands),strict=True):
        v[IDX[frozenset(p)]]=w
    return v


def check(n):
    cards=list(DECK)
    Random(988+n).shuffle(cards)
    board=tuple(cards[:5])
    options={s:[cards[5+5*s:7+5*s], [cards[7+5*s],cards[5+5*((s+1)%n)]],
                cards[8+5*s:10+5*s]] for s in range(n)}
    weights={s:[2+(s%3),1+(s%2),3] for s in range(n)}
    ref={s:[reference_rank(board+tuple(p)) for p in options[s]] for s in range(n)}
    sums=np.zeros(n)
    total=count=0
    for bits in product(range(3),repeat=n):
        hands=[options[s][j] for s,j in enumerate(bits)]
        if len(set().union(*hands))!=2*n:
            continue
        mass=prod(weights[s][j] for s,j in enumerate(bits))
        ranks=[ref[s][j] for s,j in enumerate(bits)]
        wins=np.array([r==max(ranks) for r in ranks])
        sums+=mass*wins/wins.sum()
        total+=mass
        count+=1
    exact=sums/total
    ws={s+1:vector(options[s],weights[s]) for s in range(n)}
    _,_,rv,stats=deal(board,ws,32768,5500+n)
    estimated=equity(rv)
    errors=[abs(estimated[s+1]['share']-exact[s]) for s in range(n)]
    assert max(errors)<.02
    return dict(legal=count,exact=exact.tolist(),sampled=estimated,max_error=max(errors),sampling=stats)


def hu(spot):
    # Solve again without stored labels. Integrate defender mixing against sampled runouts.
    solved=estimate(spot)
    board=tuple(spot['board'])
    seats={1:vector(spot['hero']),2:vector(spot['villain'])}
    ids,_,rank,_=deal(board,seats,65536,5512)
    y=np.zeros((1326,len(spot['bets_bb'])))
    for pair,row in zip(spot['villain'],solved['call_policy']):
        y[IDX[frozenset(pair)]]=row
    share=(rank[1]>rank[2])+.5*(rank[1]==rank[2])
    pot=spot['pot_bb']
    values=np.column_stack([pot*share]+[pot+y[ids[2],j]*((pot+2*b)*share-b-pot)
                                        for j,b in enumerate(spot['bets_bb'])])
    target=np.asarray(solved['hero_action_ev_bb'])
    ev=np.array([values[ids[1]==IDX[frozenset(pair)]].mean(axis=0) for pair in spot['hero']])
    err=abs(ev-target)
    return dict(id=spot['id'],street=spot['street'],gap_bb=solved['gap_bb'],
                mae_bb=float(np.array(solved['hero_prior'])@err.mean(axis=1)),max_cell_error_bb=float(err.max()))

if __name__=='__main__':
    results={n:check(n) for n in range(2,10)}
    comparison=[hu(s) for s in cases() if s['split']=='holdout']
    mean=sum(v['mae_bb'] for v in comparison)/len(comparison)
    print({n:r['max_error'] for n,r in results.items()},mean)
    assert mean<=.5
    Path('poker_ai_pro_reports/joint55.json').write_text(json.dumps(dict(equity=results,hu=comparison,
        mean_hu_error_bb=mean),indent=2,allow_nan=False),encoding='utf8')
