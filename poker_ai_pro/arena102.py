"""Offline paired hold'em fixtures and an exact tiny-game solver check.

Run python -B -m poker_ai_pro.arena102. Policies must be stateless probability
functions of position, own cards, big blind and stack in BB only.
"""
from fractions import Fraction
from hashlib import sha256
from itertools import permutations, product
import json
from math import isfinite, sqrt
from random import Random
from statistics import mean, stdev

from . import prebase73
from .g54.poker_math.cards import DECK, best_rank, validate_cards
from .g54.poker_math.settlement import capped_fee
from .solve73 import solve


def kuhn():
    """J,Q,K one-card game, ante and bet one chip. Value to player one."""
    # Plan bits 0..2 bet if checked to, 3..5 call a bet, indexed by rank.
    plans=list(product((0,1),repeat=6))
    def gain(a,b,x,y):
        sign=1 if x>y else -1
        if a[x]:
            return 2*sign if b[y+3] else 1
        if b[y]:
            return 2*sign if a[x+3] else -1
        return sign
    matrix=[[Fraction(sum(gain(a,b,x,y) for x,y in permutations(range(3),2)),6)
             for b in plans] for a in plans]
    # Independent rational behavioral equilibrium converted to plan mixtures.
    third=Fraction(1,3)
    def weights(prob):
        from math import prod
        return [prod(p if bit else 1-p for bit,p in zip(plan,prob)) for plan in plans]
    p=weights([0,0,0,0,third,1])
    q=weights([third,0,1,0,third,1])
    lower=min(sum(a*b for a,b in zip(p,col)) for col in zip(*matrix))
    upper=max(sum(a*b for a,b in zip(q,row)) for row in matrix)
    result=solve(matrix)
    if lower!=upper or lower!=Fraction(-1,18) or abs(result["value"]-float(lower))>1e-9:
        raise ArithmeticError("Kuhn equilibrium mismatch")
    return dict(plans=len(plans),deals=6,exact=str(lower),engine=result["value"],gap=result["gap"])


def engine(position, hand, bb, depth):
    """Project the preflop prior onto fold/push by routing every open continue to push."""
    unit=bb//2
    target=depth*bb
    if position=="BTN/SB":
        row=prebase73.plan(hand,position=position,bb=bb,high=bb,committed=unit,
            stack=target-unit,pot=5*unit,active=2,raises=0,callers=0,minimum=2*bb,
            maximum=target,matchable=target-unit)
        return 1.-row["mass"]["fold"]
    if position!="BB":
        raise ValueError("Unrecognized position")
    _,mass,_=prebase73.prior(hand,position=position,bb=bb,due=target-bb,call=target,
        minimum=None,active=2,callers=0,raises=1,facing=(target-bb,5*unit,1),
        total=target+2*bb,stack=target-bb,matchable=target-bb,last=True,all_in=True)
    return mass[1]


def always(position,hand,bb,depth):
    return 1.


def _take(policy,position,hand,bb,depth,roll):
    p=policy(position,hand,bb,depth)
    if type(p) not in (int,float) or not isfinite(p) or not 0<=p<=1:
        raise ValueError("Expected finite probability")
    return roll<p


def play(button,blind,cards,rolls,bb=6,depth=10):
    """Net by seat plus house chips. One 0.5 BB ante outside each depth."""
    cards=validate_cards(cards)
    if (len(cards)!=9 or type(bb)!=int or bb not in (4,6) or type(depth)!=int
            or not 2<=depth<=500 or len(rolls)!=2
            or any(type(r) not in (int,float) or not 0<=r<1 for r in rolls)):
        raise ValueError("Invalid fixture")
    ante=bb//2
    total=depth*bb+ante
    if not _take(button,"BTN/SB",cards[:2],bb,depth,rolls[0]):
        result=(-bb,bb,0)
    elif not _take(blind,"BB",cards[2:4],bb,depth,rolls[1]):
        result=(bb+ante,-bb-ante,0)
    else:
        fee=capped_fee(2*total,bb,"floor")
        a,b=(best_rank(hand+cards[4:]) for hand in (cards[:2],cards[2:4]))
        # Odd chip goes to the first seat after the button.
        pot=2*total-fee
        paid=pot if a>b else 0 if a<b else pot//2
        result=(paid-total,pot-paid-total,fee)
    if sum(result)!=0 or min(result[:2]) < -total:
        raise ArithmeticError("Settlement failure")
    return result


def paired(left=engine,right=engine,*,seeds=(21,79,313),pairs=1024,bb=6,depth=10):
    """Hold the deal and seat uniforms fixed. One independent unit is a pair."""
    seeds=tuple(seeds)
    if (type(pairs)!=int or pairs<2 or len(seeds)<2 or any(type(s)!=int or s<0 for s in seeds)
            or len(set(seeds))!=len(seeds)):
        raise ValueError("Distinct nonnegative seeds and at least two pairs required")
    by_seed=[]
    diffs=[]
    for seed in seeds:
        rng=Random(seed)
        digest=sha256()
        x=y=fees=0
        for _ in range(pairs):
            cards=tuple(rng.sample(DECK,9))
            rolls=rng.random(),rng.random()
            digest.update(repr((cards,rolls)).encode())
            a,b,r=play(left,right,cards,rolls,bb,depth)
            c,d,t=play(right,left,cards,rolls,bb,depth)
            x+=a+d
            y+=b+c
            fees+=r+t
            diffs.append((a+d-b-c)/(2*bb))
        if x+y+fees:
            raise ArithmeticError("Pair imbalance")
        by_seed.append(dict(seed=seed,deal_sha256=digest.hexdigest(),left=x,right=y,fees=fees))
    n=len(diffs)
    gap=mean(diffs)
    se=stdev(diffs)/sqrt(n)
    return dict(bb=bb,depth_after_ante_bb=depth,hands=2*n,independent_pairs=n,
                net_chips=by_seed,difference_bb_per_hand=gap,paired_se=se,
                normal95=[gap-1.96*se,gap+1.96*se],
                scope="Fixed sample normal approximation over independent paired deals; restricted HU shove/fold only")


def audit():
    return dict(kuhn=kuhn(),projection="prebase73 continue as shove, BB call prior; flop-only floor rake",
                self_play=paired(),versus_always=paired(engine,always))


if __name__=="__main__":
    print(json.dumps(audit(),indent=2))
