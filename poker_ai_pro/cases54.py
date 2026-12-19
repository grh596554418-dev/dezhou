"""Frozen, outcome-free synthetic check-back or bet scenarios.

Entire sorted flop rank triples are reserved across streets and splits.
Private combinations have equal mass before physical card removal. Positions
are at the original table, with the hero in position after a check.
"""
from itertools import combinations, combinations_with_replacement
from random import Random

_RANKS='23456789TJQKA'
_DECK=[r+s for r in _RANKS for s in 'cdhs']
_ROUTES=(
    ('BTN','BTN open / BB call',8,'wide','defend'),
    ('CO','CO open / SB 3bet / CO call',24,'flat','strong'),
    ('HJ','HJ open / BB call',10,'early','defend'),
    ('BTN','CO open / BTN 3bet / CO call',20,'strong','flat'),
)
_POOL={
    'wide':'AA KK QQ JJ TT 88 66 44 22 AK AQ AJ AT KQ KJ QJ JT T9 98s 76s A5s 54s',
    'defend':'JJ TT 99 88 77 66 55 44 33 22 AQ AJ AT A9 A5s KQ KJ KT QJ QT JT T9 98 87s 76s 65s 54s',
    'early':'AA KK QQ JJ TT 99 88 77 AK AQ AJ ATs KQ KJs QJs JTs T9s A5s',
    'flat':'KK QQ JJ TT 99 88 77 AK AQ AJs ATs KQs KJs QJs JTs T9s 98s',
    'strong':'AA KK QQ JJ TT AK AQ AJs ATs KQs KJs A5s A4s 76s',
}


def _combos(tag,board):
    classes=_POOL[tag].split()
    for a,b in combinations([c for c in _DECK if c not in board],2):
        key=b[0]+a[0]
        if key in classes or (a[1]==b[1] and key+'s' in classes):
            yield [a,b]


def _compatible(left,right):
    return all(any(not set(a).intersection(b) for b in right) for a in left)


def cases():
    rng=Random(540144)
    groups=[[],[],[],[]]
    old={tuple(sorted(_RANKS.index(c) for c in f)) for f in ('A72','JT8','66K')}
    for t in combinations_with_replacement(range(13),3):
        if t in old or len(set(t))==1:
            continue
        if len(set(t))==2:
            groups[0].append(t)
        elif t[-1]-t[0]<=4:
            groups[1].append(t)
        else:
            groups[2].append(t)
    for group in groups[:3]:
        rng.shuffle(group)
    groups[3]=[groups[2].pop() for _ in range(36)]
    for street_index,street in enumerate(('flop','turn','river')):
        for i in range(48):
            texture=i//12
            j=i%12
            ranks=groups[texture].pop()
            suits=rng.sample('cdhs',3)
            if texture==3:
                suits=[suits[0]]*3
            elif texture==1 or texture==0 and j%2:
                suits[2]=suits[0]
            board=[_RANKS[r]+s for r,s in zip(ranks,suits)]
            rng.shuffle(board)
            board+=rng.sample([c for c in _DECK if c not in board],street_index)
            position,route,pot,h,v=_ROUTES[(j+texture+street_index)%4]
            hero_pool,villain_pool=_combos(h,board),_combos(v,board)
            hp,vp=list(hero_pool),list(villain_pool)
            for _ in range(100):
                hero=rng.sample(hp,10)
                villain=rng.sample(vp,10)
                if (_compatible(hero,villain) and _compatible(villain,hero)
                        and any(set(a).intersection(b) for a in hero for b in villain)):
                    break
            else:
                raise ValueError('Unable to construct compatible ranges')
            effective=pot*(2,4,8)[(j+texture)%3]
            bets=([pot//4,pot//2,pot*3//2],[pot//3,pot,pot*2])[(j//2+texture)%2]
            yield dict(id=f'{street}_{i:02d}',street=street,board=board,position=position,
                       split='holdout' if j//3==j%3+1 else 'dev',
                       route=route+' / check through'*street_index+' / check',
                       hero=hero,villain=villain,pot_bb=pot,bets_bb=bets,effective_bb=effective)
