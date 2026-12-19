"""Offline held-out fixtures and reproducible release checks."""
import sys, json, hashlib
from pathlib import Path
from math import isclose
from statistics import stdev
if '--baseline' in sys.argv:
    sys.path.insert(0,str(Path(sys.argv[2]).resolve()))
from tests.spots55 import _build
from poker_ai_pro.retrieval58 import retrieve,_hash,_validated
from poker_ai_pro.lookup59 import ASSET

def cases():
    for i,(cards,board) in enumerate([(['As','Ks'],['Qs','Js','Ts','6d','7h']),
                                    (['4d','8h'],['As','Ks','Qs','Js','Ts'])]):
        r=_build('oracle64'+str(i),2,1,'river',dict(preflop=[(1,15),(2,15)],
            flop=[(2,0),(1,0)],turn=[(2,0),(1,0)],river=[(2,82)]),{1:100,2:100})
        r['input_snapshot']['state'].update(hero_cards=cards,visible_cards=board)
        yield ('win','split')[i],r
    for i,street in enumerate(('preflop','flop','turn','river')):
        for fish in (False,True):
            name=('squid_' if fish else 'standard_')+street
            n=9 if fish else 3+i
            order=[*range(4,n+1),1,2,3]
            lines=dict(preflop=[(s,22) for s in (order if i else order[:1])])
            for previous in ('flop','turn'):
                if street in ('preflop',previous): break
                lines[previous]=[(s,0) for s in [*range(2,n+1),1]]
            if i: lines[street]=[(2,23+i)]
            r=_build('held64'+name,n,3 if i else order[1],street,lines,dict.fromkeys(order,183+3*i))
            snap=r['input_snapshot']
            snap['state'].update(hero_cards=['9s','9d'] if fish else ['Kh','Td'],
                visible_cards=['8d','6s','Ts','Ac','7h'][:(0,3,4,5)[i]])
            if fish:
                snap['replay']['game']='classic-squid'
                snap['state'].update(squid_remaining=6-i,squid_owners=['present']*(2+i)+['absent']*(7-i))
            yield name,r

def old():
    assert Path(sys.modules['poker_ai_pro.retrieval58'].__file__).resolve().parents[1]==Path(sys.argv[2]).resolve()
    out={}
    for name,r in cases():
        q=retrieve(r,generalize=True,samples=512,seed=64321)
        assert q['level']=='L3',(name,q['reason'],q.get('detail'))
        out[name]=_hash(q)
    Path('poker_ai_pro_reports/reference64.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__' and '--baseline' in sys.argv:
    old()

def check_raw(r):
    """Collect raw sample payoffs independently from the existing scalar accumulator."""
    from poker_ai_pro.multi55 import run
    import inspect
    lines,base=inspect.getsourcelines(run)
    marker=base+next(i for i,x in enumerate(lines) if "t['squares']+=" in x)
    values={}
    def observe(frame,event,arg):
        if event=='line' and frame.f_lineno==marker:
            loc=frame.f_locals
            values.setdefault(loc['move'],[]).append(loc['value'])
        return observe
    prev=sys.gettrace()
    try:
        sys.settrace(lambda f,e,a:observe if f.f_code is run.__code__ else None)
        m=run(r,samples=37,seed=921,paired=True)
    finally:
        sys.settrace(prev)
    rows=[values[a['action'],a['target']] for a in m['actions']]
    pairs={(x['i'],x['j']):x for x in m['paired']}
    assert len(pairs)==len(rows)*(len(rows)-1)//2
    for i in range(len(rows)):
        assert len(rows[i])==37
        for j in range(i+1,len(rows)):
            diffs=[a-b for a,b in zip(rows[i],rows[j])]
            assert isclose(pairs[i,j]['delta'],sum(diffs)/37,abs_tol=1e-9)
            assert isclose(pairs[i,j]['se'],stdev(diffs)/37**.5,abs_tol=1e-9)
    return len(pairs)

def controlled():
    from poker_ai_pro.loss64 import summarize
    def example(seed,shift,gap):
        rows=[('CHECK',0,shift),('BET',25,shift+gap),('BET',50,shift-2)]
        return dict(samples=500,seed=seed,actions=[dict(action=k,target=t,combined_ev=e) for k,t,e in rows],
            paired=[dict(i=i,j=j,delta=rows[i][2]-rows[j][2],se=0.) for i in range(3) for j in range(i+1,3)])
    a=example(78,79,.20)
    b=example(79,-91,.20)
    near=summarize(a,b)
    assert near['classification']=='near_optimal' and len(near['near_optimal'])==2
    assert summarize(a,b,epsilon=.10)['classification']=='clear_best'
    for row,expected in zip(near['losses'],(.20,0,2.20)):
        assert all(isclose(row[k],expected,abs_tol=1e-10) for k in ('low','estimate','high'))
    reverse=summarize(a,example(89,-44,-.60))
    assert reverse['classification']=='insufficient' and not reverse['near_optimal']
    return near

def verify():
    assert __debug__
    root=Path('poker_ai_pro_reports')
    reference=json.loads((root/'reference64.json').read_bytes())
    catalog=json.loads(ASSET.read_bytes())
    records={}
    for name,r in cases():
        assert _hash(_validated(r)[3]) not in catalog
        before=_hash(r)
        q=retrieve(r,generalize=True,review=True,samples=512,seed=64321)
        review=q.pop('review')
        assert _hash(r)==before and q['recommendation'] is None
        q['math'].pop('paired',None)
        if name.startswith('squid_'):
            m=review['maximin']
            assert len(m['runs'])==2 and m['holdout_loss']==q['generalization']['holdout_loss']
            for run in m['runs']:
                assert all(isclose(row['loss'],max(0.,run['mixed_floor']-row['worst_case']),abs_tol=1e-8) for row in run['pure'])
        assert reference[name]==_hash(q),name
        assert review['classification']!='unavailable',(name,review)
        if name in ('win','split'):
            expected=112 if name=='win' else 15
            assert review['classification']=='clear_best'
            assert {x['action']:x['estimate'] for x in review['losses']}=={'FOLD':expected,'ALL_IN':0.}
        records[name]=dict(review=review,strict_status=q['generalization']['status'],raw_pairs=check_raw(r))
        print(name,review['classification'],records[name]['raw_pairs'],flush=True)
    assert set(records)==set(reference)
    (root/'accept64.json').write_text(json.dumps(dict(cases=records,controlled=controlled()),indent=2,allow_nan=False))
if __name__=='__main__' and '--baseline' not in sys.argv:
    verify()
