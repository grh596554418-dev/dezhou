"""Compare 3 paired seeds on the same 81 decisions, including the original 41."""
from collections import Counter
from pathlib import Path
import json

ROOT=Path(__file__).parent/"poker_ai_pro_reports"
def read(name):return json.loads((ROOT/(name+'.json')).read_bytes())
def join(n):
    win=read('windows'+str(n))
    more=read('seeds'+str(n)+'_100')
    assert win['version']==more['version']==n
    main={r['input']:r for r in win['runs'] if r['level']=='B'}
    trials={(r['input'],r['seed']):r for r in more['results']}
    assert len(main)==81 and len(trials)==len(more['results'])==162
    out={}
    for k,r in main.items():
        group=[r,trials[k,79],trials[k,313]]
        assert r['seed']==21 and all(t['verify81']['status']=='verified' and t['lp_error']<1e-7 for t in group)
        first=[t['first'] for t in group]
        status='action' if len(set(v[0] for v in first))>1 else 'size' if len(set(map(tuple,first)))>1 else 'same'
        out[k]=dict(first=first,status=status,n=[t['n'] for t in group],label=r['confidence']['label'])
    return main,out
def analyze():
    if not __debug__:raise RuntimeError('Assertions required')
    a,old=join(95)
    b,new=join(100)
    assert old.keys()==new.keys()
    stress={x['input']:x for x in read('audit98')['rows']}
    rows=[]
    for k,r in b.items():
        c=r['confidence']
        report=r['verify81']['scenario100']
        assert report['switch']==c['switches'].get('scenario') and report['sensitive']==r['scenario_sensitive']
        for p in report['conflicts']:
            assert abs(sum(p[f] for f in ('neutral_delta','response','speed','interaction'))-p['gap'])<1e-7
        pre=old[k]
        post=new[k]
        rows.append(dict(key=r['session']+str(r['first_frame']),input=k,focus=pre['label']=='高度不确定',
            before=pre,after=post,primary=report['primary'],axes=report['axes'],reasons=c['reasons'],
            switches=c['switches'],action_check=stress[k]['repeat'] if k in stress else None))
    def stats(items):
        return dict(groups=len(items),before=Counter(x['before']['status'] for x in items),
            after=Counter(x['after']['status'] for x in items),
            primary=Counter(x['primary'] or 'no_scenario_flip' for x in items),
            labels=Counter(x['after']['label'] for x in items),
            transitions=Counter(x['before']['status']+' -> '+x['after']['status'] for x in items),
            budget2400=sum(x['after']['n'].count(2400) for x in items))
    focus=[x for x in rows if x['focus']]
    assert len(focus)==41
    return dict(all=stats(rows),focus=stats(focus),other=stats([x for x in rows if not x['focus']]),rows=rows)
if __name__=='__main__':
    d=analyze()
    print(d['all'],d['focus'])
    (ROOT/'review100.json').write_text(json.dumps(d,ensure_ascii=False,indent=1),encoding='utf8')
