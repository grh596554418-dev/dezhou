"""Independent v69/v70 replay with matched input, profile cutoff and seed."""
from pathlib import Path
import json,sys,hashlib,math
from contextlib import closing
from collections import Counter
HERE=Path(__file__).resolve().parent
ROOT=HERE/'poker_ai_pro_reports'
if len(sys.argv)>2 and __name__=='__main__':
    sys.path.insert(0,str(Path(sys.argv[2]).resolve()))
from build61 import iter_corrected
from accept67 import HandProfileSnapshot,_hash
from poker_ai_pro.g54_offline_tree import evaluate
from poker_ai_pro.live_panel_version import LIVE_PANEL_VERSION
from tests.spots55 import _build

def capture(record,db,view,n,seed):
    h=_hash(record)
    q=evaluate(record,history_db=db,profile_snapshot=view,samples=n,seed=seed)
    assert _hash(record)==h and q['recommendation'] is None
    rows=q['actions']
    assert len({(x['action'],x['target']) for x in rows})==len(rows)
    for a in rows:
        if a['total_ev'] is not None:
            assert math.isclose(a['total_ev'],a['chip_ev']+a['squid_ev'],abs_tol=1e-7)
        if a['action']=='ALL_IN':
            branches=q['all_in_branches']
            assert sum(x['count'] for x in branches.values())==n
            assert math.isclose(a['chip_ev'],sum(x['chip_ev_contribution'] for x in branches.values()),abs_tol=1e-7)
    valid=all(x['total_ev'] is not None for x in rows)
    best=max(x['total_ev'] for x in rows) if valid else None
    overlap=None
    if LIVE_PANEL_VERSION==70:
        from poker_ai_pro.offline_review.unified69 import estimate
        decision=estimate(q,lambda q:"")
        assert bool(decision["actions"])==valid
        overlap=decision.get("sampling_overlap")
    return dict(input=h,n=n,seed=seed,sampling_overlap=overlap,ranges=_hash(q['ranges']),
        responses=q['response_regimes'],allin=q['all_in_branches'],
        group=sum(bool(x['chosen_group']) for x in q['history_responses'].values()),
        best=[[x['action'],x['target']] for x in rows if valid and x['total_ev']==best],
        rows=[{k:x[k] for k in ('action','target','chip_ev','squid_ev','total_ev')} for x in rows])

def run(folder):
    assert __debug__
    db=folder/'poker_ai_pro_history.sqlite'
    digest=lambda:hashlib.sha256(db.read_bytes()).hexdigest()
    before=digest()
    assert before==json.loads((ROOT/'replay68.json').read_bytes())['history_sha']
    targets={(a['session'],a['frame']) for a in json.loads((ROOT/'accept69.json').read_bytes())}
    focus={x['frame'] for x in json.loads((ROOT/'sensitivity68.json').read_bytes())['matches']}
    runs={}
    for label,i,r in iter_corrected(folder):
        if (label,i) not in targets:continue
        rep=r['input_snapshot']['replay']
        v=HandProfileSnapshot().pin(db,rep['hand_id'],rep['timestamp'])
        with closing(v.db):
            for n,seed in ([(400,21),(1200,70),(1200,71)] if label=='b' and i in focus else [(400,21)]):
                runs[f'{label}{i}_{seed}']=capture(r,db,v,n,seed)
    assert len(runs)==len(targets)+2*len(focus)
    for depth in range(4):
        r=_build('depth'+str(depth),9,4+depth,'preflop',dict(preflop=[(4+j,t) for j,t in enumerate([24,78,190][:depth])]),dict.fromkeys(range(1,10),600))
        runs[f'pf{depth}']=capture(r,None,None,400,21)
    assert before==digest()
    if LIVE_PANEL_VERSION==69:
        (ROOT/'control70.json').write_text(json.dumps(runs,indent=1,allow_nan=False))
        return
    assert LIVE_PANEL_VERSION==70
    old=json.loads((ROOT/'control70.json').read_bytes())
    assert old.keys()==runs.keys()
    for k,a in runs.items():
        b=old[k]
        assert all(a[f]==b[f] for f in ['input','ranges','seed','n'])
        assert [(r['action'],r['target']) for r in a['rows']]==[(r['action'],r['target']) for r in b['rows']]
        if k.startswith('b') and int(k.split('_')[0][1:]) in focus:
            print(k,b['best'],a['best'],*[round(y['allin']['all_fold']['count']/a['n'],3) for y in (b,a)])
    (ROOT/'accept70.json').write_text(json.dumps(runs,indent=1,allow_nan=False))
if __name__=='__main__':run(Path(sys.argv[1]))
