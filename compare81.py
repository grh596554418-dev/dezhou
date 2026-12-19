"""Account for all 129 original v47 windows and the 111 which showed an estimate."""
from pathlib import Path
import json,sys
from collections import Counter


def run(root,source):
    old=json.loads((root/'poker_ai_pro_reports'/'v47_final_a_v47_final_b_window_audit.json').read_bytes())
    new=json.loads(source.read_bytes())
    lookup={(r['session'],i):r for r in new['runs'] for i in r['frames']}
    rejected={(label,i) for label,i,_ in new['rejected']}
    assert len(lookup)==407 and rejected=={('b',4931)}
    covered=set()
    results=[]
    for label in ('a','b'):
        prior=old[label.upper()]
        for record in prior['per_window']:
            w=record['window']
            keys=[(label,i) for i in record['ledger_ready_frames']]
            covered.update(keys)
            matches=[lookup[k] for k in keys if k in lookup]
            assert all(k in lookup or k in rejected for k in keys)
            shown=bool(record['rendered'] or record['widget_only_display'])
            states=sorted({item['level'] for item in matches})
            picks=[]
            for sample in matches:
                if sample['first'] and sample['first'] not in picks:
                    picks.append(sample['first'])
            status=('no_ready_input' if not keys else 'invalid_ledger' if not matches
                    else 'mixed' if len(states)>1 else states[0])
            results.append(dict(session=label,start=w['start'],end=w['end'],street=w['street'],original_display=shown,
                                widget_only=bool(record['widget_only_display']),frames=[i for _,i in keys],
                                status=status,leaders=picks,source_groups=len({r['input'] for r in matches})))
    assert len(results)==129 and sum(r['original_display'] for r in results)==111
    assert covered==set(lookup)|rejected
    return dict(scope='Recomputed corrected snapshots in the original display windows. This measures eligibility, not real-time widget delivery. Original v47 IDs, no new games.',
                original=Counter(r['status'] for r in results if r['original_display']),
                other=Counter(r['status'] for r in results if not r['original_display']),windows=results)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    result=run(Path(sys.argv[1]),Path(sys.argv[2]))
    print(result['original'],result['other'])
    Path(sys.argv[3]).write_text(json.dumps(result,indent=1),encoding='utf8')
