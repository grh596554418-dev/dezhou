import json
from scipy.optimize import linprog
import numpy as np
from pathlib import Path
root=Path('poker_ai_pro_reports')
d=json.loads((root/'accept73.json').read_bytes())
diff=[]
for x in d['runs']:
    b=x['baseline']
    if b['level']!='B':continue
    A=np.array(b['payoff'])
    m,n=A.shape
    r=linprog([0]*m+[-1],A_ub=np.column_stack((-A.T,np.ones(n))),b_ub=np.zeros(n),A_eq=[[1]*m+[0]],b_eq=[1],bounds=[(0,1)]*m+[(None,None)],method='highs')
    assert r.success
    diff.append(abs(-r.fun-b['solution']['value']))
print(len(diff),max(diff))
assert len(diff)==18 and max(diff)<1e-7
