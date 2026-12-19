"""Small preflop contrast plus two offline repeats of previously divergent spots."""
import argparse
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from quality75 import run_pinned,inputs,history_sha,check,ranked
from tests.spots55 import _build
from poker_ai_pro.base73 import run

def evaluate(args):
    key,r,db,seed,n=args
    opts=dict(seed=seed,refine=False,samples=n,sampling_risk=True)
    q=run_pinned(r,db,**opts) if db else run(r,**opts)
    check(q)
    lead=ranked(q)[1][0]
    b=q['baseline']
    return dict(key=key,seed=seed,n=n,first=[lead['action'],lead['target']],
                prior=b.get('diagnostic76'),all_fold=q['all_in_branches']['all_fold']['count'],
                alternatives=[{k:r[k] for k in ('action','target','chip_ev','squid_ev','mc95','total_ev','policy_weight')}
                              for r in q['actions']])

if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    db=a.root/'poker_ai_pro_history.sqlite'
    history_sha(db)
    records,refs=inputs(a.root)
    jobs=[]
    for k in ('a312','a420','b3058','b4377','b1429'):
        for seed in (751,752):
            jobs.append((k,records[k+'_21'],db,seed,6000))
    for name,line,hero in [('utg',[],4),('button',[(s,None) for s in range(4,10)],1),
                           ('multi',[(s,60) for s in (4,5,6)],7),('jam',[(4,597),(5,597)],6)]:
        for hand in ('7c2d','AsAh','JsTd'):
            r=_build(name,9,hero,'preflop',dict(preflop=line))
            r['input_snapshot']['state']['hero_cards']=[hand[:2],hand[2:]]
            jobs.append((name+'_'+hand,r,None,21,1200))
    out=[]
    with ProcessPoolExecutor(max_workers=5) as pool:
        for row in pool.map(evaluate,jobs):
            print(row['key'],row['seed'],row['first'],flush=True)
            out.append(row)
    assert len(out)==22
    history_sha(db)
    a.out.write_text(json.dumps(out,ensure_ascii=False,indent=1,allow_nan=False),encoding='utf8')
