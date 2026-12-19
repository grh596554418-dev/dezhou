"""Generalized small HU fold/call prior. No reference lookup at inference."""
from pathlib import Path
from functools import lru_cache
import json
import numpy as np
from .pf_ranges import COMBOS
from .post_range53 import _features

INDEX={frozenset(h):i for i,h in enumerate(COMBOS)}
FILE=Path(__file__).with_suffix('.json')

def design(board,hands,fraction):
    valid,made,nuts,draw=_features(tuple(board))
    ids=[INDEX[frozenset(h)] for h in hands]
    if not valid[ids].all() or not fraction>0:
        raise ValueError('Invalid private cards or price')
    x=made[ids]-.5
    z=np.log1p(fraction)
    t=(5-len(board))/2
    ones=np.ones(len(ids))
    return np.column_stack([ones,x,x*x,draw[ids],ones*z,x*z,ones*t,x*t,
                            draw[ids]*t,nuts[ids],x*x*t,ones*z*t])


def fit(records):
    if not records or any(s['split']!='dev' for s in records):
        raise ValueError('Calibration accepts only development scenarios')
    X,Y=[],[]
    for s in records:
        for i,bet in enumerate(s['bets_bb']):
            X.append(design(s['board'],s['villain'],bet/s['pot_bb']))
            Y.append(np.asarray(s['call_policy'])[:,i])
    x=np.vstack(X)
    y=np.concatenate(Y)
    beta=np.zeros(x.shape[1])
    ridge=.2*np.eye(len(beta))
    for _ in range(40):
        p=1/(1+np.exp(-x@beta))
        step=np.linalg.solve(x.T@((p*(1-p))[:,None]*x)+ridge,x.T@(p-y)+ridge@beta)
        beta-=step
        if abs(step).max()<1e-9:
            break
    return beta.tolist()


@lru_cache(1)
def coefficients():
    return np.array(json.loads(FILE.read_bytes())['beta'])


def calls(board,hands,fraction):
    return 1/(1+np.exp(-design(board,hands,fraction)@coefficients()))

if __name__=='__main__':
    import sys
    data=json.loads(Path(sys.argv[1]).read_bytes())
    result=dict(training_sha256=data['input_sha256'],count=len(data['records']),beta=fit(data['records']))
    FILE.write_text(json.dumps(result,indent=2),encoding='utf8')
