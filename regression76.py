"""Repeatable release comparison. Use an external frozen recording root, never live inputs."""
import argparse
import json
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
from accept75 import history_sha, iter_corrected, ROOT
from quality75 import run_pinned, independent_value
from poker_ai_pro import base73
from poker_ai_pro.live_panel_version import LIVE_PANEL_VERSION
from poker_ai_pro.offline_review.unified69 import estimate, ranked
from poker_ai_pro.offline_review.training_capture import display
from poker_ai_pro.solve73 import solve

ADDITIONAL = {'a401','a720','a1168','a1838','b488','b1684','b3102','b4427'}
SEEDS = (21,79,313)
EXTRA_SEEDS = (127,521,997)


def run_one(args):
    db, key, record, seed, fixed = args
    before = base73.digest(record)
    start = perf_counter()
    opt = dict(refine=False, samples=fixed,sampling_risk=True) if fixed else {}
    q = run_pinned(record,db,seed=seed,**opt)
    seconds = perf_counter()-start
    assert base73.digest(record)==before
    b=q['baseline']
    decision=estimate(q,display)
    assert b['input_sha256']==base73.digest(record['input_snapshot'])
    assert b['panel_version']==LIVE_PANEL_VERSION
    info=dict(key=key,seed=seed,level=b['level'],street=q['street'],samples=q['samples'],
              status=decision['status'],time_s=round(seconds,4),input=b['input_sha256'],
              current_profile=sum(bool(a.get('chosen_personal')) for a in q['history_responses'].values()))
    if b['level']=='blocked':
        assert not decision['actions'] and decision['status']=='missing_total'
        return info
    rows=q['actions']
    assert 1<=len(decision['actions'])<=3
    assert b['level']=='B'
    lead=ranked(q)[1][0]
    assert decision['actions'][0]['target']==lead['target']
    assert decision['actions'][0]['action']==lead['action']
    assert lead['policy_weight']==max(b['solution']['policy'])
    info.update(first=[lead['action'],lead['target']],overlap=decision.get('sampling_overlap'),
                sensitive=decision.get('scenario_sensitive'),confidence=decision.get('confidence'),
                ess=b['min_effective_samples'],columns=b['columns'],payoff=b['payoff'],
                lp_value=b['solution']['value'],moves=b['actions'],label=decision['text'].splitlines()[0],
                mixed=b['solution']['policy'],all_fold=q['all_in_branches']['all_fold']['count'],
                ev=[[a['chip_ev'],a['squid_ev'],a.get('mc95')] for a in rows])
    if key=='b1429':
        i,j=b['actions'].index(['RAISE',1246]),b['actions'].index(['ALL_IN',2213])
        assert b['payoff'][i]==b['payoff'][j]
        assert rows[j]['trace']['refund_chips']-rows[i]['trace']['refund_chips']==967*q['samples']
    width=9 if len(b['columns'])>=9 else 3
    game=[row[:width] for row in b['payoff']]
    raw=solve(game)['policy']
    for i,row in enumerate(rows):
        if row['action']=='CHECK':
            for j,other in enumerate(rows):
                if other['action']=='FOLD' and game[i]==game[j]:
                    raw[i]+=raw[j]
                    raw[j]=0.
    pick=max(range(len(raw)),key=lambda i:(raw[i],min(game[i]),game[i][0],rows[i]['action']=='CHECK'))
    info['base_pick']=b['actions'][pick]
    return info


def summarize(runs, keys):
    result={}
    for k in sorted(keys):
        part=[r for r in runs if r['key']==k and 'first' in r]
        if not part:
            continue
        kinds={r['first'][0] for r in part}
        all_moves={tuple(r['first']) for r in part}
        result[k]=dict(picks=[r['first'] for r in part],variation='action' if len(kinds)>1
                       else 'size' if len(all_moves)>1 else 'same',
                       original_stable=len({tuple(r['base_pick']) for r in part})==1,
                       overlap=part[0]['overlap'])
    return dict(counts=Counter(r['variation'] for r in result.values()),
                original_stable=sum(x['original_stable'] for x in result.values()),runs=result)


def run(args):
    db=args.root.resolve()/'poker_ai_pro_history.sqlite'
    before=history_sha(db)
    ref={r['key'].split('_')[0]:r for r in json.loads((ROOT/'accept75.json').read_bytes())['runs']}
    jobs=[]
    keys=set(ref)
    extra=ADDITIONAL if args.extra else set()
    for label,i,r in iter_corrected(args.root.resolve()):
        key=f'{label}{i}'
        if key not in keys|extra:
            continue
        if args.only and key not in args.only:
            continue
        seeds=EXTRA_SEEDS if key in extra else SEEDS
        if key in keys:
            assert base73.digest(r['input_snapshot'])==ref[key]['baseline']['input_sha256']
            if ref[key]['baseline']['level']=='blocked':
                seeds=seeds[:1]
        if args.single:
            seeds=seeds[:1]
        jobs.extend((db,key,r,s,args.fixed) for s in seeds)
    assert {j[1] for j in jobs}==((keys|extra) if not args.only else set(args.only))
    frames=set()
    runs=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(run_one,jobs):
            runs.append(row)
            assert row['level']==(ref[row['key']]['baseline']['level'] if row['key'] in ref else 'B')
            if row['key'] not in frames:
                frames.add(row['key'])
                print(row['key'],row.get('first'),row['samples'],flush=True)
    main=summarize(runs,keys)
    more=summarize(runs,extra)
    maxima=[]
    for row in runs:
        if 'first' in row and row['seed']==21:
            maxima.append(independent_value(dict(payoff=row['payoff'],solution=dict(value=row['lp_value']))))
    assert history_sha(db)==before
    print('main',main['counts'],'original',main['original_stable'],'extra',more['counts'],
          'LP',max(maxima,default=None),flush=True)
    return dict(version=LIVE_PANEL_VERSION,history=before,primary=main,additional=more,
                max_lp_error=max(maxima,default=None),runs=runs)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--extra',action='store_true')
    p.add_argument('--single',action='store_true')
    p.add_argument('--workers',type=int,default=5)
    p.add_argument('--only',nargs='+')
    p.add_argument('--fixed',type=int)
    a=p.parse_args()
    a.output.write_text(json.dumps(run(a),ensure_ascii=False,allow_nan=False,indent=1),encoding='utf8')
