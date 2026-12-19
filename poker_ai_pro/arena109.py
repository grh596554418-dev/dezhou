"""Paired test of BB changes against five fixed button styles in arena102.

The comparison holds the BTN policy fixed. Its paired seat swap is identical
in both arms, so the BB chip difference is divided by two hands. This is
a return comparison under specified simulations, not population calibration.
"""
from functools import lru_cache
from hashlib import sha256
from math import sqrt
from random import Random

from . import arena102
from .g54.poker_math.hand_masks import mask_rank
from .pf_ranges import COMBOS, strength
from .short109 import defend


STYLES = dict(tight=.643, selective=.564, medium=.498, loose=.404, any_two=0.)
PILOT = (1091,1092,1093)
HOLDOUT = (1097,1098,1099,1100,1101,1102)


def pushes(hand,cut):
    return round(strength(hand,10),6)>=cut


@lru_cache(maxsize=5304)
def calls(hand,bb):
    original = arena102.engine("BB",hand,bb,10)
    return original,defend(hand,(1-original,original,0.))[1]


def candidate(position,hand,bb,depth):
    if position=="BB" and depth==10:
        return calls(tuple(hand),bb)[1]
    return arena102.engine(position,hand,bb,depth)


def compare(seeds=HOLDOUT,pairs=20000,bb=6):
    seeds = tuple(seeds)
    if (type(pairs)!=int or pairs<2 or bb not in (4,6) or len(seeds)<2
            or any(type(s)!=int or s<0 for s in seeds) or len(set(seeds))!=len(seeds)):
        raise ValueError("Expected independent seeds, standard blind and fixed pair count")
    n = pairs*len(seeds)
    results = {}
    rows = []
    for seed in seeds:
        rng = Random(seed)
        digest = sha256()
        counts = {name:[0,0,0] for name in STYLES}
        for _ in range(pairs):
            cards = tuple(rng.sample(arena102.DECK,9))
            rolls = rng.random(),rng.random()
            digest.update(repr((cards,rolls)).encode())
            old,new = calls(cards[2:4],bb)
            if not old<=rolls[1]<new:
                continue
            # All styles use the same board. A fold by BTN makes the
            # difference exactly zero. Evaluate the forced push once.
            old_chips = arena102.play(arena102.always,arena102.engine,cards,rolls,bb,10)[1]
            new_chips = arena102.play(arena102.always,candidate,cards,rolls,bb,10)[1]
            delta = new_chips-old_chips
            # Independent seven-card evaluator, direct settlement: pot after
            # flooring the 3% rake is 20.5 BB. BB takes a possible odd chip.
            a,b = (mask_rank(h+cards[4:]) for h in (cards[:2],cards[2:4]))
            net = 41*bb//2
            award = net if b>a else (net+1)//2 if b==a else 0
            if delta!=award-9*bb:
                raise ArithmeticError("Independent BB settlement disagrees with arena102")
            for name,cut in STYLES.items():
                if pushes(cards[:2],cut):
                    counts[name][0]+=1
                    counts[name][1]+=delta
                    counts[name][2]+=delta*delta
        rows.append(dict(seed=seed,deal_sha256=digest.hexdigest(),counts=counts))
    for name,cut in STYLES.items():
        changes,total,squares = (sum(v) for v in zip(*(r["counts"][name] for r in rows)))
        gain = total/(2*bb*n)
        se = sqrt(max(0.,(squares-total*total/n)/(n-1)/n))/(2*bb)
        # 2.576 gives a two-sided 99% normal interval per style.
        results[name]=dict(push=sum(pushes(h,cut) for h in COMBOS)/len(COMBOS),
                           changed=changes,gain_bb_per_hand=gain,paired_se=se,
                           normal99=[gain-2.576*se,gain+2.576*se])
    old,new = (sum(v)/len(COMBOS) for v in zip(*(calls(h,bb) for h in COMBOS)))
    return dict(bb=bb,depth=10,independent_pairs=n,by_seed=rows,styles=results,
                original_bb_call=old,candidate_bb_call=new,
                passed=all(r["changed"]>=100 and r["normal99"][0]>0
                           for r in results.values()))


def acceptance109():
    """Disjoint six-seed runs per blind, with no pilot reuse."""
    runs = []
    for bb,offset in ((6,0),(4,100)):
        seeds = tuple(s+offset for s in HOLDOUT)
        if set(seeds).intersection(PILOT):
            raise ValueError("Holdout overlaps pilot")
        result = compare(seeds,20000,bb)
        if not result["passed"]:
            raise AssertionError("Inconclusive short-stack policy comparison")
        runs.append(result)
    return runs


if __name__=="__main__":
    import json
    print(json.dumps(acceptance109(),indent=2,allow_nan=False))
