"""Independent payer check from the order statistics of the next new holders."""
from accept67 import example
from accept75 import inputs,history_sha
from quality75 import run_pinned
from poker_ai_pro.base73 import run
from math import isclose,prod
from pathlib import Path
import sys,json


def inspect(q):
    b=q['baseline']
    audit=b.get('squid79')
    if b['level']=='blocked':
        assert not audit
        return None
    h=audit['hero']
    missing=set(range(1,10))-set(audit['holders'])
    bb=audit['bb']
    assert set(audit['nonholders'])==missing
    assert audit['remaining']==len(missing)-1 and audit['payer_cost']==48*bb
    assert audit['payer_swing']==54*bb and audit['included_in_total']
    assert audit['speeds']==[1,.5,2]
    def check(row):
        awards=row['award']
        assert len(awards)==9 and isclose(sum(awards)+row['split']+row['holder_win'],1)
        assert all(v>=0 and (s in missing or v==0) for s,v in enumerate(awards,1))
        assert row['hero_award']==awards[h-1]
        for i,w in enumerate(audit['speeds']):
            def tail(n):
                # All other eligible seats must be drawn before our seat.
                return prod((j/(w+j)) for j in range(1,n))
            p=0.
            if h in missing:
                p=(1-sum(awards))*tail(len(missing))+(sum(awards)-awards[h-1])*tail(len(missing)-1)
            assert abs(p-row['payer'][i])<1e-8
            assert abs(6*bb-54*bb*p-row['transfer'][i])<1e-7
            delta=54*bb*(audit['reference']['payer'][i]-p)
            assert abs(delta-row['delta'][i])<1e-7
            assert abs(max(0,delta)-row['break_even_extra'][i])<1e-7
    check(audit['reference'])
    for row,action in zip(audit['rows'],q['actions'],strict=True):
        check(row)
        assert [row['action'],row['target']]==[action['action'],action['target']]
        assert abs(row['delta'][0]-action['squid_ev'])<1e-7
        assert abs(action['chip_ev']+row['delta'][0]-action['total_ev'])<1e-7
    return audit


def verify(root):
    db=root/'poker_ai_pro_history.sqlite'
    sha=history_sha(db)
    tests=[]
    for n in range(8):
        for held in ([False,True] if n else [False]):
            r=example(4,'turn')
            state=r['input_snapshot']['state']
            hero=state['actor']
            order=[i for i in range(1,10) if i!=hero]
            owners=([hero]+order if held else order)[:n]
            state.update(squid_remaining=8-n,squid_owners=['present' if i in owners else 'absent' for i in range(1,10)])
            a=inspect(run(r,refine=False,samples=100,seed=17))
            assert a['hero_holds']==held and a['remaining']==8-n
            tests.append(a)
    real={}
    for key,r in inputs(root)[0].items():
        q=run_pinned(r,db,seed=21,samples=80,refine=False)
        real[key]=inspect(q)
    assert sum(a is None for a in real.values())==6
    assert history_sha(db)==sha
    print('synthetic',len(tests),'real available',sum(a is not None for a in real.values()))
    return dict(scope='Structural checks only. 100 draws per synthetic case and 80 per replay, neutral responses, eventual settlement.',synthetic=tests,real=real)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    Path(sys.argv[2]).write_text(json.dumps(verify(Path(sys.argv[1])),indent=1,allow_nan=False),encoding='utf8')
