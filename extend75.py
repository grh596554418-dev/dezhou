"""Independent, high-budget offline spot checks. Training budgets are unchanged."""
from concurrent.futures import ProcessPoolExecutor
import json
import sys
from pathlib import Path

from quality75 import ROOT, history_sha, inputs, ranked, run_pinned


def repeat(job):
    key, record, db, seed = job
    q = run_pinned(record, db, seed=seed, refine=False, samples=6000)
    lead = ranked(q)[1][0]
    moves = [{k:r[k] for k in ('action','target','total_ev','chip_ev','squid_ev','mc95','policy_weight')}
             for r in q['actions']]
    return dict(key=key, seed=seed, n=q['samples'], first=[lead['action'], lead['target']],
                rows=moves, all_fold=q['all_in_branches']['all_fold']['count'])


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    root = Path(sys.argv[1]).resolve()
    db = root/'poker_ai_pro_history.sqlite'
    history_sha(db)
    records, _ = inputs(root)
    refs = json.loads((ROOT/'quality75.json').read_bytes())['seeds']['runs']
    jobs = [(key, records[key], db, seed) for key, item in refs.items()
            if item['variation'] != 'same' for seed in (751, 752)]
    out = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for row in pool.map(repeat, jobs):
            print(row['key'], row['seed'], row['first'], flush=True)
            out.append(row)
    history_sha(db)
    (ROOT/'extended75.json').write_text(json.dumps(out, allow_nan=False, indent=1), encoding='utf8')
