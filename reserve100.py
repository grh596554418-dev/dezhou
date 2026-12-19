"""Audit all changes induced by the V100 high-risk reservation against fixed-n replay."""
from replay82 import Path, json, groups, run_pinned, verify_matrix, history_sha, digest, estimate, display
import sys

def verify(root):
    def read(n):return json.loads(Path('poker_ai_pro_reports/windows%d.json'%n).read_bytes())
    a,b=read(99),read(100)
    db=root/'poker_ai_pro_history.sqlite'
    assert __debug__ and history_sha(db)==a['history_sha']==b['history_sha']
    jobs,_,_=groups(root)
    records={m['input']:record for m,record,_ in jobs}
    contrasts=[]
    for old,row in zip(a['runs'],b['runs'],strict=True):
        assert old['input']==row['input'] and old['level']==row['level']
        if old['n']==row['n']:
            assert old['payoff_sha']==row['payoff_sha'] and old['first']==row['first']
        if row['level']!='B' or row['n']==old['n']:
            continue
        record=records[row['input']]
        q=run_pinned(record,db,seed=21)
        audit=q['paired71']['adaptive97']
        assert (row['n']==2400)==audit.get('risk100',{}).get('triggered',False)
        repeat=run_pinned(record,db,seed=21,refine=False,samples=row['n'],sampling_risk=True)
        assert repeat['actions']==q['actions'] and repeat['baseline']['payoff']==q['baseline']['payoff']
        assert digest(q['baseline']['payoff'])==row['payoff_sha']
        d=estimate(q,display,require_verified=True)
        assert d['verify81']==row['verify81']
        contrasts.append(dict(key=row['session']+str(row['first_frame']),before=old['first'],after=row['first'],
            old_n=old['n'],n=row['n'],fixed_match=True,trace=audit['trace'],risk=audit.get('risk100'),
            lp_error=verify_matrix(q),label=d['confidence']['label']))
    assert history_sha(db)==b['history_sha']
    return contrasts

if __name__=='__main__':
    items=verify(Path(sys.argv[1]))
    print([(r['key'],r['n'],r['before'],r['after']) for r in items])
    Path(sys.argv[2]).write_text(json.dumps(items,indent=1),encoding='utf8')
