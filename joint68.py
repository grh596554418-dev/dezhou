"""Offline paired audit only. Never mix different engines' EV scales."""
from contextlib import closing
from pathlib import Path
from math import isclose
from unittest.mock import patch
import hashlib, json, sys
from accept67 import (HandProfileSnapshot, CUTOFF, GAME, example, calculate,
                      numbers, _hash)
from poker_ai_pro.history import postmix67
from poker_ai_pro.history.postscan67 import scan
from poker_ai_pro.retrieval58 import retrieve


def require(ok, message):
    if not ok:
        raise ValueError(message)


def weights(a):
    g,p = a['group_weight'],a['personal_weight']
    for name,w in [('group',g),('personal',p)]:
        n=a[name+'_hands']
        require(isclose(w,min(.25,n/(n+36))) and
                (not w or (n>=5 and a[name]['opportunities']>=12)), 'sample weight')
    require(not p or (g and a['identity_confirmed']), 'identity or peers missing')
    require(isclose(a['prior_weight'],(1-g)*(1-p)) and
            isclose(a['net_group_weight'],g*(1-p)) and
            isclose(a['prior_weight']+a['net_group_weight']+p,1), 'double weight')
    return [a['prior_weight'],a['net_group_weight'],p]


def keyed(rows):
    values={(k,t):v for k,t,v in rows}
    require(len(values)==len(rows), 'duplicate action')
    return values


def compare(record,path,v):
    initial=_hash(record)
    theory=retrieve(record,generalize=True,review=True,samples=512,seed=64321)
    catalog=retrieve(record,contract={'model':'squid59'},samples=32)
    require(theory['level']=='L3' and not theory['match'] and
            theory['math']['status']=='approximate' and
            catalog['match_reason']=='outside_catalog' and not catalog['match'] and
            catalog['fingerprint']==theory['fingerprint'], 'unexpected retrieval, review fixture')
    math=keyed([(a['action'],a['target'],a['combined_ev']) for a in theory['math']['actions']])
    full=calculate(record,path,v)
    original=postmix67.mixes
    def masked(group):
        # Keep actual peer set (including the exclusion of the matched player).
        def limited(*args,**kwargs):
            g,p,audit=original(*args,**kwargs)
            zero=(0.,)*4
            return (g if group else zero),zero,audit
        with patch.object(postmix67,'mixes',limited):
            return calculate(record,path,v)
    group=masked(True)
    prior=masked(False)
    require(initial==_hash(record) and prior['ranges']==group['ranges']==full['ranges'],
            'state or ranges changed')
    x,y,z=[keyed(numbers(q)) for q in (prior,group,full)]
    require(x.keys()==y.keys()==z.keys(), 'menu changed')
    uses=[weights(a) for a in full['history_responses'].values() if a['simulated_uses']]
    require(y==z or any(w[2] for w in uses),'unexplained personal shift')
    require(x==y or any(w[1] for w in uses),'unexplained peer shift')
    return dict(input_sha256=initial,level=theory['level'],reason=theory['match_reason'],
                squid59=catalog['match_reason'],review=theory['review']['classification'],
                status=theory['generalization']['status'],weights=uses,
                theory_only=sorted(math.keys()-x.keys()),
                actions=[dict(action=k[0],target=k[1],theory_l3=math.get(k),
                              prior=x[k],group=y[k],full=z[k],
                              group_delta=y[k]-x[k],personal_delta=z[k]-y[k]) for k in x])


def audit(path):
    digest=lambda:hashlib.sha256(path.read_bytes()).hexdigest()
    before=digest()
    v=HandProfileSnapshot().pin(path,'joint68',CUTOFF)
    with closing(v.db):
        rows=list(scan(path,GAME,CUTOFF,'',connection=v.db))
        ids=set()
        for r in rows:
            if r['street']!='flop':continue
            _,p,_=postmix67.mixes(rows,street='flop',kind=r['raise_number'],active=r['active'],
                 position=r['position'],prior=r['prior_call'],size=r['size'],depth=r['depth'],player=r['player_id'])
            if p[0]:ids.add(r['player_id'])
        runs={street+str(n):compare(example(n,street),path,v)
              for street in ('flop','turn','river') for n in (2,4)}
        for i,player in enumerate(sorted(ids)):
            r=example(4,'flop')
            r['input_snapshot']['replay']['reviewed_player_ids']={'3':player}
            runs['known'+str(i)]=compare(r,path,v)
    require(digest()==before,'database changed')
    return dict(db_sha256=before,as_of=CUTOFF,runs=runs,
                scope='Synthetic inputs. L3 conditional simulation is not solver policy. Deltas within v67 only.',
                weights=['v67_response_prior','peers','personal'])


if __name__=='__main__':
    print(json.dumps(audit(Path(sys.argv[1])/'poker_ai_pro_history.sqlite'),allow_nan=False,indent=2))
