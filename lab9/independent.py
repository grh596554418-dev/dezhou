import itertools as it, sys, json
from pathlib import Path
root=Path(sys.argv[1] if len(sys.argv)>1 else r'D:\项目\德州')
sys.path.insert(0,str(root))
if not __debug__: raise RuntimeError('Use assertions')
def value(a,b):
    # a: opening bet then call after checking. b: bet vs check then call vs bet.
    v=0
    for i,j in it.permutations(range(3),2):
        sign=1 if i>j else -1
        raised=1-b[3+j]+2*sign*b[3+j]
        checked=(1-b[j])*sign+b[j]*(2*sign*a[3+i]-(1-a[3+i]))
        v+=a[i]*raised+(1-a[i])*checked
    return v/6
def audit(a,b):
    pure=list(it.product((0.,1.),repeat=6))
    v=value(a,b)
    return v,max(value(x,b) for x in pure)-v,v-min(value(a,x) for x in pure)
def verify(p):
    a=[p['0:'+r+':']['b'] for r in 'JQK']+[p['0:'+r+':xb']['c'] for r in 'JQK']
    b=[p['1:'+r+':x']['b'] for r in 'JQK']+[p['1:'+r+':b']['c'] for r in 'JQK']
    return audit(a,b)
if __name__=='__main__':
    from common9 import project
    for d in json.loads((project/'poker_ai_pro_reports/theory01/kuhn.json').read_bytes())['runs']:
        z=verify(d['policy']);print(d['mode'],z)
        assert abs(z[0]-d['curve'][-1]['value'])<1e-9 and abs(sum(z[1:])-d['curve'][-1]['nashconv'])<1e-9
        assert abs(z[0]+1/18)<.003
