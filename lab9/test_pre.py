from functools import lru_cache
from solver import Solver
from pre import *

class Push:
    n=3
    root=()
    hands=(('As','Ah'),('Tc','Td'),('7c','2d'))
    orders=list(itertools.permutations(range(3)))
    def __init__(self):
        deck=[c for c in DECK if all(c not in h for h in self.hands)]
        r=random.Random(369)
        self.scores=[]
        for _ in range(128):
            v=mask_showdown(r.sample(deck,5),dict(enumerate(self.hands)))
            self.scores.append([sorted(v.values()).index(v[i]) for i in range(3)])
    def player(self,s):
        if not s:return -1
        if len(s)==4 or s[1:]==('F','F'):return -2
        return len(s)-1
    def chance(self,s):return [(o,1/6) for o in self.orders]
    def child(self,s,a):return s+(a,)
    def info(self,s):
        p=self.player(s)
        return SEATS[p+6]+' '+describe(self.hands[s[0][p]])[0]+' '+''.join(s[1:])
    def actions(self,s):return ('F','C' if 'J' in s else 'J')
    def utility(self,s):
        w=np.zeros((128,9)); w[:,7]=.5; w[:,8]=1.
        live=np.zeros_like(w,bool);live[:,8]=True
        for p,a in enumerate(s[1:],6):
            live[:,p]=a!='F'
            if a!='F':w[:,p]=19.5
        rank=np.zeros_like(w)
        rank[:,6:]=np.array(self.scores)[:,s[0]]
        return settle(w,live,rank)[0][:,6:].mean(0)

def test():
    import json
    from common9 import out
    j=json.loads((out/'pre.json').read_text())
    assert len(j['buckets'])==169 and len(j['rows'])==72
    for r in j['rows']:
        assert sum(g['n'] for g in r['policy'])==1326
        for k in ['test_routes','train_routes']:
            assert sum(r[k]['players'])==sum(r[k]['bets'])==1326*(11 if r['depth']==20 else 12)
    assert j['mixed']['short_raise']>0 and j['mixed']['sidepots']>0
    w=np.array([[10,20,40]+[0]*6],float)
    ranks=np.array([[3,2,1]+[0]*6])
    net,side=settle(w,w>0,ranks)
    assert side==1 and np.allclose(net[0,:3],[34.5*.97-10.5,20*.97-20.5,-20.5])
    net,_=settle(w,w>0,ranks*0)
    assert np.allclose(net[0,:3],[11.5*.97-10.5,21.5*.97-20.5,21.5*.97-20.5])
    base_rows=json.loads((out/'pre_base.json').read_text())['rows']
    def jam_stats(rows):
        return dict(all_jam=sum(all(g['pick']=='jam' for g in a['policy']) for a in rows),
                    rate=sum(g['n'] for a in rows for g in a['policy'] if g['pick']=='jam')/(1326*len(rows)))
    rows=j['rows']
    gaps=[]
    for a,b in zip(rows,base_rows):
        assert a['actions']==b['actions'] and np.allclose(np.sum(a['ranges'],axis=1),1,atol=.0001)
        baseline=np.average([g['test'] for g in b['policy']],axis=0,weights=[g['n'] for g in b['policy']])
        pressure=np.average([g['pressure_test'] for g in a['policy']],axis=0,weights=[g['n'] for g in a['policy']])
        gaps.append(max(0,float(np.minimum(baseline,pressure).max()-a['test_EV'])))
    result=dict(base=jam_stats(base_rows),robust=jam_stats(rows),max_fixed_robust_gap=max(gaps),
        pressure_base=sum(a['base_under_pressure'] for a in rows)/72,
        pressure_robust=sum(a['test_by_environment'][1] for a in rows)/72)
    assert result['pressure_robust']>result['pressure_base']
    print(result)
    save('pre_check.json',result)
    sl=Solver(Push())
    base=sl.evaluate()
    sl.train(300)
    end=sl.evaluate()
    assert end['nash_conv']<base['nash_conv']
    print(base,end)
    save('pre3.json',dict(iterations=300,initial=base,final=end,policy=sl.policy()))
if __name__=='__main__':test()
