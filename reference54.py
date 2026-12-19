"""Frozen v53 strategy convention plus an independent scalar-deal LP certificate."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import json,sys
import numpy as np
from poker_ai_pro.cases54 import cases
from poker_ai_pro.post_ref53 import solve
from audit_post_lp53 import audit

def certify(spot):
    try:
        result=solve(spot,limit=60000,tolerance=.001)
    except ArithmeticError:
        # Retain the same payoff definition, certify against original .01 BB contract.
        result=solve(spot,limit=240000,tolerance=.0025)
    # Independent scalar enumeration and dual HiGHS certificate, not a fitted reference.
    proof=audit(result,check_legacy=False)
    return dict(**result,proof=proof)

def digest(inputs):
    return sha256(json.dumps(inputs,sort_keys=True,separators=(',',':')).encode()).hexdigest()

if __name__=='__main__':
    data=list(cases())
    print('Locked',digest(data),len(data),flush=True)
    assert len(set(s['id'] for s in data))==len(data)==144
    assert len({tuple(sorted(c[0] for c in s['board'][:3])) for s in data})==144
    for name in ('dev','holdout'):
        selected=[s for s in data if s['split']==name]
        with ProcessPoolExecutor(max_workers=5) as pool:
            refs=list(pool.map(certify,selected))
        path=Path(sys.argv[1])/('ref54_'+name+'.json')
        path.write_text(json.dumps(dict(input_sha256=digest(selected),records=refs),
                                   allow_nan=False,separators=(',',':')),encoding='utf8')
        print(name,len(refs),max(s['proof']['gap_bb'] for s in refs),flush=True)
