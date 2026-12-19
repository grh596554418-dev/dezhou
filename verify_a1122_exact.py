import json,itertools,math,hashlib
from fractions import Fraction as F
from pathlib import Path
p=Path('poker_ai_pro_reports/solver_v47_a1122')
read=lambda n:json.loads((p/n).read_bytes())
orders=read('orders.json')
result=read('result.json')
N=math.comb(46,5)
assert len(orders)==8 and all(sum(d.values())==N for d in orders.values())
assert read('manifest.json')['target_gap_bb']==1e-7
assert read('config.json')['decision']['pot']==354
def value(policy,seat):
    total=F(0)
    for t,hist in orders.items():
        i,j,k=map(int,t)
        x=policy[0][i]
        a=policy[1][j] if x==2 else 0
        b=policy[2][2*k+a] if x==2 else 0
        live=[(1,2),(0,1,2),tuple([0]+[s for s,y in [(1,a),(2,b)] if y])][x]
        paid=[(0,0,0),(102,0,0),(204 if a+b else 102,102*a,102*b)][x]
        pot=354+sum(paid)
        net=pot-min(18,F(3*pot,100))
        total-=paid[seat]
        for rank,n in hist.items():
            best=max(rank[s] for s in live)
            if seat in live and rank[seat]==best:
                total+=net*F(n,N*sum(rank[s]==best for s in live))
    return total/8
pol=[]
for rows in result['policies']:
    assert all(max(row)==1 and sum(row)==1 for row in rows)
    pol.append([row.index(1) for row in rows])
gaps=[]
for seat,width in enumerate([3,2,2]):
    baseline=value(pol,seat)
    best=max(value(pol[:seat]+[alt]+pol[seat+1:],seat) for alt in itertools.product(range(width),repeat=len(pol[seat])))
    gaps.append(str(best-baseline))
assert gaps==['0']*3
report=dict(boards=N,total=8*N,unilateral_strategies=[9,4,16],exact_gain=gaps,hashes={f:hashlib.sha256((p/f).read_bytes()).hexdigest() for f in ['orders.json','manifest.json','result.json','config.json']})
(p/'rational_check.json').write_text(json.dumps(report,indent=2),'utf8')
print(gaps)
