"""Transfer from a sampled blind-vs-blind push/fold game. No claim of full NLHE equilibrium."""
import json
from pathlib import Path
from functools import lru_cache
import numpy as np

from .pf_ranges import COMBOS, CLASSES, DEPTHS, hand_class, strength, _TIGHTNESS

_INDEX = np.array([CLASSES.index(hand_class(c)) for c in COMBOS])
_REPS = [COMBOS[i] for i in np.unique(_INDEX,return_index=True)[1]]


@lru_cache(maxsize=1)
def calibration():
    data = json.loads(Path(__file__).with_name('pf_cal52.json').read_bytes())
    if tuple(data['classes']) != CLASSES:
        raise ValueError('Calibration class mismatch')
    return data


def scores(depth_bb,position,history):
    """Positive combination likelihood and ordinal score, indexed by COMBOS.

    HU blueprint strategies condition the aggression/continuation priors.
    Position and non-jam adjustments are transfer assumptions. Do not
    interpret these scores or policies as multiway equilibria.
    """
    if not np.isfinite(depth_bb) or depth_bb<=0:
        raise ValueError('Invalid effective depth')
    data=calibration()
    depth = min(max(depth_bb,DEPTHS[0]),DEPTHS[-1])
    left=max(d for d in DEPTHS if d<=depth)
    right=min(d for d in DEPTHS if d>=depth)
    fraction=(depth-left)/max(1,right-left)
    def prior(name):
        row=data['strategies']
        return ((1-fraction)*np.asarray(row[str(left)][name])
                +fraction*np.asarray(row[str(right)][name]))
    jam,call=prior('jam'),prior('call')
    equity=np.asarray(data['random'])
    ordinal=np.array([strength(c,depth) for c in _REPS])
    offset=_TIGHTNESS.get(position,0.)
    score=.63*ordinal+.37*(.2+1.60*(equity-.33))+.025*(jam+call-.5)-.25*offset
    score=np.clip(np.where(score>.90,.90+.55*(score-.90),score),.01,.995)
    # Anchor the top of the ordinal scale irrespective of position and depth.
    # This is not a 100% showdown equity or a rule for squid utility.
    score[CLASSES.index('AA')]=1.
    likelihood=np.ones_like(score)
    for action,target in history:
        if action in ('blind','sb','bb','ante'):
            continue
        if target is None and action in ('fold','check'):
            target=0
        if not np.isfinite(target) or target<0:
            raise ValueError('Invalid target')
        pressure=min(target/depth_bb,1.)
        level=.40+offset+.079*np.log1p(min(target,depth))
        if action in ('3bet','4bet','5bet','reraise','re-raise'):
            level+=.035
        cont=1/(1+np.exp((level-score)/.08))
        attack=1/(1+np.exp((level+.17-score)/.07))
        if action in ('raise','bet','open','reraise','re-raise','3bet','4bet','5bet',
                      'allin','jam','shove','all-in','all_in'):
            blend=.08+.60*pressure
            chance=(1-blend)*cont*attack+blend*jam
        elif action in ('call','limp'):
            # At a stack-sized price flatting does not cap the range.
            chance=(1-pressure)*cont*(1-attack)+pressure*(.68*call+.32*cont)
        elif action=='fold':
            chance=1-cont
        elif action=='check':
            chance=1-attack
        else:
            raise ValueError(f'Unknown action {action!r}')
        likelihood*=.0001+.9998*chance
    return np.maximum(likelihood[_INDEX],1e-200),score[_INDEX]
