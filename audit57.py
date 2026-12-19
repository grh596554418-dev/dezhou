"""Independent inclusion-exclusion oracle for the nine-seat round."""
from math import fsum,isclose
from itertools import combinations
from pathlib import Path
from collections import Counter
import json
from poker_ai_pro.squid57 import forecast
from poker_ai_pro.foundation import SquidRound
from poker_ai_pro.g54_offline_tree import evaluate
from tests.spots55 import spots,table

def oracle(seat,missing,w):
    # Probability seat's exponential clock rings last.
    if seat not in missing: return 0.
    return fsum((-1)**n*w[seat-1]/(w[seat-1]+sum(w[s-1] for s in sub))
        for n in range(len(missing)) for sub in combinations(sorted(missing-{seat}),n))
def full():
    rows=Counter()
    err=zero=0.
    seats=set(range(1,10))
    for n in range(9):
        for h in combinations(range(1,10),n):
            for w in [[1]*9,[9,5,7,1,4,8,6,2,3]]:
                for bb in (4,6):
                    f=forecast(SquidRound(frozenset(h),bb),w)
                    zero=max(zero,abs(fsum(f['transfer'].values())))
                    assert abs(sum(f['payer'].values())-1)<1e-10
                    for s in seats:
                        prob=oracle(s,seats-set(h),w)
                        err=max(err,abs(f['payer'][s]-prob))
                        assert abs(f['transfer'][s]-bb*6*(1-9*prob))<1e-8
                    rows[8-n]+=1
    assert err<1e-10 and zero<1e-8
    return dict(by_remaining=rows,max_probability_error=err,max_imbalance=zero)
def check():
    def calc(r,w=None,n=32):
        a=evaluate(r,seed=55,multiway_baseline=True,samples=n,squid_weights=w)
        assert a['status']=='approximate',a.get('reason')
        if 'squid' in a and a['squid']:
            hero=a['squid']['hero']
            seats=set(range(1,10))
            owners=r['input_snapshot']['state']['squid_owners']
            missing={s for s in seats if owners[s-1]=='absent'}
            prior={winner:{s:oracle(s,missing-{winner},w) for s in seats} for winner in missing|{0}}
            for row in a['actions']:
                x=row['squid']
                award=dict(x['award'])
                award[0]=x['no_award']
                assert abs(sum(award.values())-1)<1e-10
                assert not any(award.get(s,0) for s in seats-missing)
                for s in seats:
                    q=fsum(award.get(t,0)*prior[t][s] for t in prior)
                    assert abs(q-x['payer'][s])<1e-8
                    assert abs(36-324*q-x['transfer'][s])<1e-8
                assert abs(row['squid_delta']-x['transfer'][hero]+x['reference_transfer'])<1e-8
        elif r['input_snapshot']['replay']['game']=='classic-squid':
            raise AssertionError('Missing round forecast')
        return a['actions']
    normal=0
    for name,r in spots():
        if name=='classic_squid':continue
        assert calc(r)==calc(r,list(range(1,10)))
        normal+=1
    counts=Counter()
    for street in ('preflop','flop','turn','river'):
        r=table(9,street)
        r['input_snapshot']['replay']['game']='classic-squid'
        for k in range(1,9):
            r['input_snapshot']['state'].update(squid_owners=['absent']*(k+1)+['present']*(8-k),squid_remaining=k)
            rows=calc(r,list(range(1,10)))
            for a in rows:
                assert abs(a['combined_ev']-a['chip_ev']-a['squid_delta'])<1e-8
                if a['action'] in ('CHECK','FOLD'):assert abs(a['squid_delta'])<1e-10
            counts[street]+=len(rows)
    r=dict(spots())['classic_squid']
    samples=[]
    for scale in [.25,1,4]:
        w=[1]*9
        w[2]=scale
        rows=calc(r,w,1000)
        assert all(abs(a['chip_ev']-b['chip_ev'])<1e-9 for a,b in zip(rows,samples[0]['rows'])) if samples else True
        samples.append(dict(weight=scale,prior_payer=1/(1+scale),rows=[{k:a[k] for k in ('action','target','chip_ev','combined_ev','squid_delta','standard_error')} for a in rows]))
    assert max(abs(a['squid_delta']-b['squid_delta']) for a,b in zip(samples[0]['rows'],samples[2]['rows']))>1
    return dict(standard_cases=normal,actions=counts,scenarios=samples)
if __name__=='__main__':
    a=full()
    print(a,flush=True)
    b=check()
    print(b['actions'])
    Path('poker_ai_pro_reports/value57.json').write_text(json.dumps(dict(oracle=a,verification=b),allow_nan=False,indent=2))
