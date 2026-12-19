"""Regenerate via python -B -m poker_ai_pro.generate_pf_cal52 in project root."""
from pathlib import Path
from itertools import combinations
from hashlib import sha256
import json
import numpy as np

from .pf_ranges import CLASSES, DEPTHS, COMBOS, hand_class

SEED = 520169
PAIRS = 384
RANDOM = 8192
ROUNDS = 6000


def matchups():
    cards = np.array(list(combinations(range(52),2)),dtype=np.int64)
    classes = np.array([CLASSES.index(hand_class(c)) for c in COMBOS])
    i,j = np.nonzero(~(cards[:,None,:,None]==cards[None,:,None,:]).any(axis=(2,3)))
    code = classes[i]*169+classes[j]
    counts = np.bincount(code,minlength=169**2)
    assert counts.min()>0 and counts.sum()==1326*1225
    return cards,classes,i,j,code,counts


def equity(rng, holes):
    from .pf_draw52 import rank7
    n = len(holes)
    board = np.empty((n,5), dtype=np.int64)
    for k in range(5):
        x = rng.integers(0,52,n)
        while True:
            bad = ((holes==x[:,None]).any(axis=1) | (board[:,:k]==x[:,None]).any(axis=1))
            if not bad.any():
                break
            x[bad] = rng.integers(0,52,bad.sum())
        board[:,k] = x
    a = rank7(np.column_stack([holes[:,:2],board]))
    b = rank7(np.column_stack([holes[:,2:],board]))
    return (a>b)+.5*(a==b)


def sample(seed=SEED):
    rng = np.random.default_rng(seed)
    cards,classes,i,j,code,counts = matchups()
    def deal(labels, n):
        order = labels.argsort(kind='stable')
        size = np.bincount(labels)
        starts = size.cumsum()-size
        chunks = []
        for begin in range(0,len(size), max(1,65536//n)):
            part = slice(begin,begin+max(1,65536//n))
            idx = rng.integers(starts[part],starts[part]+size[part],size=(n,len(size[part])))
            pick = order[idx.ravel()]
            hands = np.column_stack([cards[i[pick]],cards[j[pick]]])
            chunks.append(equity(rng,hands).reshape(idx.shape).mean(axis=0))
        return np.concatenate(chunks)
    random = deal(classes[i],RANDOM)
    matrix = deal(code,PAIRS).reshape(169,169)
    return random, (matrix+1-matrix.T)/2, counts.reshape(169,169)/counts.sum()


def solve(eq, joint, d, rounds=ROUNDS):
    # Chip payoffs relative to SB folding. BB minimizes SB EV.
    base = 2.5 * joint.sum(axis=1)
    change = joint*((2*d+1)*eq-d+.5-2.5)
    regret = np.zeros((2,len(eq),2))
    cumulative = np.zeros((2,len(eq)))
    for t in range(1,rounds+1):
        den = regret.sum(axis=2)
        x,y = np.divide(regret[:,:,1],den,out=np.full_like(den,.5),where=den>0)
        gain = np.stack([base+np.einsum('ij,j->i',change,y),
                         -np.einsum('ij,i->j',change,x)])
        policy = np.stack([x,y])
        regret[:,:,0] -= policy*gain
        regret[:,:,1] += (1-policy)*gain
        np.maximum(regret,0,out=regret)
        cumulative += t*policy
    x,y = cumulative/(rounds*(rounds+1)/2)
    hi = np.maximum(0,base+np.einsum('ij,j->i',change,y)).sum()
    lo = (base*x).sum()+np.minimum(0,np.einsum('ij,i->j',change,x)).sum()
    return dict(jam=x.tolist(), call=y.tolist(),gap_bb=float(hi-lo))


def main():
    random,eq,joint = sample()
    expected = (eq*joint).sum(axis=1)/joint.sum(axis=1)
    data = dict(classes=CLASSES,seed=SEED,rounds=ROUNDS,boards_per_ordered_pair=PAIRS,
                random_draws_per_class=RANDOM, random=random.tolist(),
                matrix_sha256=sha256(eq.astype('<f8').tobytes()).hexdigest(),
                max_random_diff=float(abs(expected-random).max()),
                calibration='HU SB push/fold BB call/fold, ante .5 BB each, no rake or squid',
                strategies={d:solve(eq,joint,d) for d in DEPTHS})
    print(data['max_random_diff'],{d:r['gap_bb'] for d,r in data['strategies'].items()},flush=True)
    Path(__file__).with_name('pf_cal52.json').write_text(json.dumps(data,allow_nan=False),encoding='utf8')


if __name__=='__main__':
    main()
