"""Offline diagnostic of incremental preflop histories, never publish a model."""
from collections import Counter
from contextlib import closing
from pathlib import Path
import json
import sys

from poker_ai_pro.history import store, response_models as rm
from poker_ai_pro.history.raise_responses import scan, response_levels, response_mix, shrunk_response

ACTIONS=('fold','call','raise')
CUTOFF='2026-12-14T00:00:00+08:00'


def eligible(db):
    flow={}
    raw=list(scan(None,rm.GAME,CUTOFF,'',connection=db,audit=flow))
    allowed=[r for r in raw if rm.training_allowed(r) and r['source_sha256']]
    return allowed,dict(flow=flow['flow'],pre_isolation=counts(raw),post_isolation=counts(allowed))


def counts(rows):
    return dict(hands=len({r['hand_id'] for r in rows}),opportunities=len(rows),
                sources=len({r['source_sha256'] for r in rows}))


def predict(history, row, prior):
    group,personal,_=response_levels(history,kind=row['raise_number'],active=row['active'],
        position=row['position'],prior=row['prior_call'],size=row['size'],depth=row['depth'],
        player=row['player_id'])
    cap=.25
    population=shrunk_response(prior,response_mix(group,cap=cap))
    individual=shrunk_response(population,response_mix(personal,cap=.25))
    return (prior,population,individual),bool(group),bool(personal)


def score(rows):
    rows=sorted(rows,key=lambda r:(r['as_of_julian'],r['hand_id'],r['seq']))
    if len({(r['hand_id'],r['seq']) for r in rows})!=len(rows):
        raise ValueError('Duplicate opportunity')
    hands={}
    for r in rows:
        meta=r['as_of_julian'],r['source_sha256']
        if hands.setdefault(r['hand_id'],meta)!=meta or r['action'] not in ACTIONS:
            raise ValueError('Invalid hand')
    if len(hands)<=5:
        return dict(status='insufficient')
    cutoff=list(hands.values())[4][0]
    seed=[r for r in rows if r['as_of_julian']<=cutoff]
    sources={r['source_sha256'] for r in seed}
    observed=Counter(r['action'] for r in seed)
    prior=tuple((observed[k]+1)/(len(seed)+3) for k in ACTIONS)
    targets=[r for r in rows if r['as_of_julian']>cutoff and r['source_sha256'] not in sources]
    if not targets:
        return dict(status='insufficient')
    per_hand={}
    for r in targets:
        train=[x for x in rows if x['as_of_julian']<r['as_of_julian']
               and x['source_sha256']!=r['source_sha256']]
        estimates,g,p=predict(train,r,prior)
        initial,used,_=predict(seed,r,prior)
        estimates=(prior,initial[1],*estimates[1:])
        summary=per_hand.setdefault(r['hand_id'],dict(history=counts(train),frozen_group_used=0,group_used=0,personal_used=0,
                                opportunities=0,loss=[0.,0.,0.,0.]))
        summary['opportunities']+=1
        summary['frozen_group_used']+=int(used)
        summary['group_used']+=int(g)
        summary['personal_used']+=int(p)
        for i,est in enumerate(estimates):
            summary['loss'][i]+=sum((prob-(act==r['action']))**2 for act,prob in zip(ACTIONS,est))
    scores={key:sum(h['loss'][i] for h in per_hand.values())/len(targets)
            for i,key in enumerate(('frozen','frozen_group','rolling_group','rolling_group_personal'))}
    return dict(status='diagnostic_only',initial=counts(seed),test=counts(targets),
                frozen_prior=dict(zip(ACTIONS,prior)),brier=scores,
                frozen_group_used=sum(h['frozen_group_used'] for h in per_hand.values()),
                group_used=sum(h['group_used'] for h in per_hand.values()),
                personal_used=sum(h['personal_used'] for h in per_hand.values()),
                by_hand=list(per_hand.values()))


def report(path):
    with closing(store.connect(path,read_only=True)) as db:
        db.execute('BEGIN')
        rows,audit=eligible(db)
    return dict(cutoff_exclusive=CUTOFF,game=rm.GAME,audit=audit,result=score(rows),
        method=['Diagnostic proxy for preflop response to raises only. No changes to the model or history.',
                'Order by scan as_of (end/review time, including corrections), not guaranteed play order or historical snapshots.',
                'First five hands including ties define frozen Laplace-smoothed prior, not an engine or Solver baseline.',
                'Test later other sources. Rolling profiles exclude current source, same-time and future hands.',
                'Existing response_levels + response_mix sample thresholds. Both caps 0.25 per g54_offline_tree. Frozen group uses only seed hands. Current reviewed identities.',
                'Brier = mean sum of squared errors over fold/call/raise. Lower is better. Opportunities within a hand are dependent.',
                'Exploratory only. Small sample. Does not test postflop, EV, profit, automatic publication or real-time advice.'])


if __name__=='__main__':
    out=report(Path(sys.argv[1]))
    Path('poker_ai_pro_reports/forecast65.json').write_text(json.dumps(out,indent=2,allow_nan=False),encoding='utf8')
    print(out['audit'],{k:v for k,v in out['result'].items() if k!='by_hand'})
