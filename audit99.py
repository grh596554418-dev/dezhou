"""Re-run every eligible group independently and compare against the previous payoffs."""
from replay82 import Path, json, groups, run_pinned, verify_matrix, history_sha, ProcessPoolExecutor, digest, estimate, display
import sys
from collections import Counter

def check(item):
    (meta,record,db),old=item
    q=run_pinned(record,db,seed=old['seed'])
    b=q['baseline']
    assert b['input_sha256']==old['input'] and digest(b['payoff'])==old['payoff_sha']
    decision=estimate(q,display,require_verified=True)
    first=decision['actions'][0]
    assert [first['action'],first['target']]==old['first']
    detail=b['squid79']['stress99']
    assert not detail['calibrated'] and not detail['used_for_policy']
    for s in detail['scenarios']:
        ev=[r['chip_ev']+d for r,d in zip(q['actions'],s['squid_ev'],strict=True)]
        assert ev==s['total_ev']
        assert s['leaders']==[i for i,v in enumerate(ev) if max(ev)-v<=1e-8]
    return dict(key=meta['session']+str(meta['first_frame']),input=old['input'],error=verify_matrix(q),detail=detail)

if __name__=='__main__':
    root=Path(sys.argv[1])
    ref=json.loads(Path('poker_ai_pro_reports/windows98.json').read_bytes())
    index={r['input']:r for r in ref['runs'] if r['level']=='B'}
    jobs,_,_=groups(root)
    work=[(job,index[job[0]['input']]) for job in jobs if job[0]['input'] in index]
    assert __debug__ and len(work)==81
    with ProcessPoolExecutor(max_workers=5) as pool:
        rows=list(pool.map(check,work))
    assert history_sha(root/'poker_ai_pro_history.sqlite')==ref['history_sha']
    out=dict(groups=len(rows),changes=Counter(s['change'] for r in rows for s in r['detail']['scenarios']),
        changed=[r['key'] for r in rows if r['detail']['leader_changed']],
        residual=max(r['detail']['max_transfer_residual'] for r in rows),
        parity=max(r['detail']['max_parity_error'] for r in rows))
    print(out)
    Path(sys.argv[2]).write_text(json.dumps(dict(out,rows=rows)),encoding='utf8')
