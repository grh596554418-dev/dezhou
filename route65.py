"""Offline route audit. Never open a database or mutate the strategy."""
from copy import deepcopy
from pathlib import Path
from inspect import signature
import json
from tests.spots55 import _build
from poker_ai_pro.retrieval58 import retrieve, _validated, _hash


def fixture(n, lead):
    """Dealer 1 is hero. All call the opener. Seat 2 leads once, then again on river."""
    order=[*range(4,n+1),1,2,3]
    post=[*range(2,n+1),1]
    lines={'preflop':[(s,17) for s in order], 'river':[(s,32) for s in post[:-1]]}
    for street in ('flop','turn'):
        lines[street]=[(s,24 if street==lead else 0) for s in post]
    r=_build('route65',n,1,'river',lines,dict.fromkeys(order,273))
    snap=r['input_snapshot']
    snap['state'].update(hero_cards=['Qd','Js'],visible_cards=['Qh','8d','5s','2c','Tc'])
    if n==9:
        snap['replay']['game']='classic-squid'
        snap['state'].update(squid_owners=['present']*4+['absent']*5,squid_remaining=4)
    return r


def query(r,n):
    return retrieve(r,generalize=True,review=True,samples=n,seed=65109)


def controls(r):
    baseline=query(r,23)
    assert baseline['level']=='L3'
    future=deepcopy(r)
    rep=future['input_snapshot']['replay']
    rep['panel_route'][-1]['evidence']=f"{rep['frame']+1}:{rep['frame']+1}:synthetic"
    denied=query(future,23)
    assert denied['level']=='L4' and not denied.get('math')
    later=deepcopy(r)
    later.update(showdown={'2':['As','Ad']},result={'winner':2},future_actions=[{'seat':1,'kind':'fold'}])
    assert query(later,23)==baseline
    checks=[]
    for k,calls in [('tight',1),('loose',89)]:
        altered=deepcopy(r)
        altered['input_snapshot']['replay'].update(reviewed_player_ids={'2':k},
            history_evidence={'2':dict(player_id=k,hands=100,call_opportunities=100,calls=calls)},
            profile_snapshot=dict(label=k),range_conditioning=dict(profile=True,route=True))
        checks.append(query(altered,23)==baseline)
    return dict(future_timestamp_rejected=denied.get('detail',denied['reason']),
                external_outcome_ignored=True,synthetic_profile_metadata_unchanged=checks)


def audit(n,samples=1024):
    a,b=(fixture(n,s) for s in ('flop','turn'))
    assert a['input_snapshot']['state']==b['input_snapshot']['state']
    ka,kb=[_validated(r)[3] for r in (a,b)]
    ra,rb=[k.pop('route') for k in (ka,kb)]
    assert ka==kb and ra!=rb and len(ka['active'])==n
    values=[]
    for lead,r in zip(('flop','turn'),(a,b)):
        q=query(r,samples)
        assert q['level']=='L3' and q['recommendation'] is None
        m=q['math']
        seat=m['ranges']['seats'][2]
        values.append(dict(lead=lead,route=seat,hero_equity=m['equity'][1],
                           ev=[dict(action=x['action'],target=x['target'],combined_ev=x['combined_ev']) for x in m['actions']],
                           decision_key=q['fingerprint'],classification=q['review']['classification'],
                           strict_status=q['generalization']['status']))
    left,right=values
    assert left['route']['effective_combos']!=right['route']['effective_combos']
    assert [(x['action'],x['target']) for x in left['ev']]==[(x['action'],x['target']) for x in right['ev']]
    return dict(samples=samples,seed=65109,dealt=n,pot=ka['pot'],game=ka['game'],
                shared_key_without_route=_hash(ka),runs=values,controls=controls(a))


if __name__=='__main__':
    assert __debug__
    report=dict(cases=[audit(n) for n in (3,9)],entry=str(signature(retrieve)),
        scope='Synthetic river prefixes. Comparisons of Monte Carlo outputs demonstrate sensitivity only, not policy strength.',
        implementation='retrieval58.retrieve -> multi55._state -> post_range53.ranges uses position, depth and ledger actions. No history DB or profile snapshot argument in this path. Metadata perturbation alone is not a loaded-profile test. Separate live paths not assessed here.')
    Path('poker_ai_pro_reports/route65.json').write_text(json.dumps(report,allow_nan=False,indent=2),encoding='utf8')
