"""Independent HiGHS LP vs sampled restricted HU game only. Needs SciPy for audit."""
from pathlib import Path
from hashlib import sha256
import json,sys
import numpy as np
from scipy.optimize import linprog
from poker_ai_pro.generate_pf_cal52 import sample
from poker_ai_pro.pf_cal52 import calibration

def main():
    d=calibration()
    _,eq,weights=sample()
    assert sha256(eq.astype('<f8').tobytes()).hexdigest()==d['matrix_sha256']
    out={}
    for depth,pol in d['strategies'].items():
        depth=int(depth)
        # Terminal chip gain over folding. With tie, SB gets 1 BB on average.
        call=weights*(eq*(depth+1.5)+(1-eq)*(.5-depth))
        steal=weights*2.5
        gain=call-steal
        # Column choices independent conditioned on BB's private class.
        # For each class, a free auxiliary variable <= 0 and <= call difference.
        constraints=np.hstack((-gain.T,np.eye(169)))
        lp=linprog(-np.r_[steal.sum(axis=1),np.ones(169)],A_ub=constraints,
                   b_ub=np.zeros(169),bounds=[(0,1)]*169+[(None,0)]*169,method='highs')
        assert lp.success
        x,y=np.array(pol['jam']),np.array(pol['call'])
        worst=np.minimum(steal.T@x,call.T@x).sum()
        best=np.maximum(0,call@y+steal@(1-y)).sum()
        assert worst-1e-6<=-lp.fun<=best+1e-6
        assert best-worst<.001
        out[depth]=dict(lp_bb=-lp.fun,lower_bb=worst,upper_bb=best,gap_bb=best-worst)
    Path(sys.argv[1]).write_text(json.dumps(out,indent=2),encoding='utf8')
    print('LP cross-check',len(out),max(x['gap_bb'] for x in out.values()))
if __name__=='__main__':
    main()
