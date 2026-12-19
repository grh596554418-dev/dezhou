"""Check top sets, restricted support and sensitivity of all observed rank changes."""
import sys,json
from pathlib import Path
from contextlib import closing
from build61 import iter_corrected
from accept67 import ROOT,HandProfileSnapshot,numbers,_hash
from poker_ai_pro.g54_offline_tree import evaluate

def top(xs):
    return [x[:2] for x in xs if x[2]==max(v[2] for v in xs)]

def run(root):
    assert __debug__
    d=json.loads((ROOT/'replay68.json').read_bytes())
    import hashlib
    db=root/'poker_ai_pro_history.sqlite'
    assert hashlib.sha256(db.read_bytes()).hexdigest()==d['history_sha']
    checks=[]
    changed={}
    for r in d['rows']:
        if r.get('top_changed'):changed[r['session'],r['frame']]=r
        if not r['policy']:continue
        menu=[[x['action'],x['target']] for x in r['policy']]
        support=[m for m,x in zip(menu,r['policy']) if x['probability']>0]
        assert abs(sum(x['probability'] for x in r['policy'])-1)<1e-8
        checks.append(dict(frame=r['frame'],session=r['session'],support=support,
            identical_menu=sorted(menu)==sorted(x[:2] for x in r['profile']),
            prior_top=top(r['prior']),profile_top=top(r['profile'])))
    extra=[]
    for label,i,r in iter_corrected(root):
        if (label,i) not in changed:continue
        t=changed[label,i]
        assert _hash(r)==t['input_sha']
        v=HandProfileSnapshot().pin(db,t['hand'],t['timestamp'])
        with closing(v.db):
            for seed,n in [(21,400),(68,2000),(69,2000),(70,2000)]:
                a=numbers(evaluate(r,samples=n,seed=seed))
                b=numbers(evaluate(r,samples=n,seed=seed,history_db=db,profile_snapshot=v))
                if seed==21:assert a==t['prior'] and b==t['profile']
                extra.append(dict(session=label,frame=i,seed=seed,n=n,prior=a,profile=b,prior_top=top(a),profile_top=top(b)))
    assert len(extra)==4*len(changed)
    (ROOT/'sensitivity68.json').write_text(json.dumps(dict(matches=checks,repeats=extra),indent=2,allow_nan=False))
    print(checks)
    for x in extra: print(x['seed'],x['prior_top'],x['profile_top'],x['prior'][2],x['profile'][2])
if __name__=='__main__':run(Path(sys.argv[1]))
