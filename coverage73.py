from tests.spots55 import table,_build,spots
from accept73 import check,ROOT
from poker_ai_pro.base73 import run,digest
from collections import Counter
import json

def classic(street,n=9,moves=()):
    order=[4,5,6,7,8,9,1,2,3]
    live=[2,3,4,5,6,7,8,9,1][:n]
    lines={'preflop':moves}
    if street!='preflop':
        lines['preflop']=[(s,18 if s in live else None) for s in order]
        for st in ['flop','turn']:
            if st==street:break
            lines[st]=[(s,0) for s in live]
    hero=order[len(moves)] if street=='preflop' else 2
    r=_build(f'classic{n}{street}{moves}',9,hero,street,lines)
    x=r['input_snapshot']
    x['state'].update(squid_remaining=5,squid_owners=['absent']*6+['present']*3)
    x['replay']['game']='classic-squid'
    return r

def small(r):
    x=r['input_snapshot']
    s=x['state']
    p=x['replay']
    def scale(v):
        if v is None:return v
        assert v%3==0
        return v//3*2
    for k in ('stacks','contributions'):s[k]=list(map(scale,s[k]))
    s['pot']=scale(s['pot'])
    p.update(blinds=[2,4],ante=2,stacks={k:scale(v) for k,v in p['stacks'].items()})
    p['legal_rule_profile']['variant']='NLHE_2_4_2_CUMULATIVE'
    for a in p['actions']+p['panel_route']:
        for k in ('amount','pot_before'):
            if k in a:a[k]=scale(a[k])
    return r

def cases():
    for n in range(2,10):
        for st in ['preflop','flop','turn','river']:
            yield f'std_{st}_{n}',table(n,st)
            if st!='preflop':yield f'classic_{st}_{n}',classic(st,n)
    for depth in range(5):
        yield f'pf{depth}',classic('preflop',moves=list(enumerate([24,78,192,402][:depth],4)))
    yield 'limp',classic('preflop',moves=[(4,6),(5,6)])
    yield 'squeeze',classic('preflop',moves=[(4,36),(5,36),(6,36)])
    yield 'sidepots',dict(spots())['river_sidepots']

if __name__=='__main__':
    if not __debug__:raise RuntimeError()
    out=[]
    for bb in (6,4):
        for name,r in cases():
            if bb==4:small(r)
            h=digest(r)
            try:
                q=run(r,refine=False,samples=32)
                check(q)
                b=q['baseline']
                assert b['level']=='B' and not b.get('history_available') and h==digest(r)
                out.append(dict(bb=bb,name=name,method=b['method'],gap=b.get('gap'),actions=len(q['actions']),input=h))
            except Exception:
                print(bb,name)
                raise
    print(len(out),Counter(x['method'] for x in out))
    (ROOT/'coverage73.json').write_text(json.dumps(out,indent=1))
