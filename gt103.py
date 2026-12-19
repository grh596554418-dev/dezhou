"""Independent restricted HU push/fold check. Supply the pinned external binary locally."""
import hashlib, json, sys
from itertools import combinations
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from poker_ai_pro.arena102 import engine, DECK

def compare(file):
    raw=Path(file).read_bytes()
    sha=hashlib.sha256(raw).hexdigest()
    assert sha=='78b4656ddace5efdb84c77811e9e7891982fb9180d9909a770e7ca4a28fd27ad'
    assert int.from_bytes(raw[:4],'little')==20000
    e=np.frombuffer(raw,dtype='<f4',offset=4).reshape(169,169).astype(float)
    assert np.all((e>=0)&(e<=1)) and .79<e[-1,154]<.85
    residual=float(abs(e+e.T-1).max())
    e=(1+e-e.T)/2
    w=np.zeros(169)
    count=np.zeros((169,52))
    hands={}
    for a,b in combinations(range(52),2):
        l,h=a//4,b//4
        i=h*13+l if a%4==b%4 else l*13+h
        count[i,[a,b]]+=1
        w[i]+=1
        hands[i]=(DECK[a],DECK[b])
    W=np.outer(w,w)-count@count.T+np.diag(w)
    assert np.all(W.sum(1)==1225*w)
    p=w/1326
    A=W/(1326*1225)*(10.5*(2*e-1)-1.5)
    # SB folds for -1 BB, steals +1.5, or risks 10.5 including ante.
    I=np.eye(169)
    bounds=[(0,1)]*169
    def lp(c,M,b,s):
        r=linprog(c,A_ub=M,b_ub=b,bounds=bounds+[s]*169,method='highs')
        assert r.success
        return r.x[:169]
    x=lp(np.r_[-2.5*p,-np.ones(169)],np.c_[-A.T,I],np.zeros(169),(None,0))
    y=lp(np.r_[np.zeros(169),np.ones(169)],np.c_[A,-I],-2.5*p,(0,None))
    def audit(x,y):
        lo=-1+2.5*p@x+np.minimum(x@A,0).sum()
        hi=-1+np.maximum(2.5*p+A@y,0).sum()
        return dict(push=float(p@x),call_unconditional_cards=float(p@y),lower=lo,upper=hi,gap=hi-lo)
    reference=audit(x,y)
    assert abs(reference['gap'])<1e-7
    actual=audit(*(np.array([engine(pos,hands[i],6,10) for i in range(169)]) for pos in ('BTN/SB','BB')))
    return dict(sha=sha,source='https://github.com/MatthewPDingle/GTOpen/blob/3785ce5a18b1c297ad34aab61665f13f6755731b/cache/preflop_eq169.bin',
                raw_symmetry_error=residual,restricted=reference,projected_prior=actual)

if __name__=='__main__':
    report=json.dumps(compare(sys.argv[1]),indent=2,allow_nan=False)
    Path(sys.argv[2]).write_text(report,encoding='utf8')
    print(report)
