"""Reachability audit of real profile inputs; no simulated outcomes count as history."""
from pathlib import Path
from collections import Counter
from contextlib import closing
import sys,json,hashlib
from poker_ai_pro.history import store, response_models
from poker_ai_pro.history.raise_responses import scan,response_levels,first_large_rows
from poker_ai_pro.g54_conditioning import history_by_id, calibrated_tendency
from poker_ai_pro.history.action_profiles import METRICS
GAME=(3,6,'classic_squid')
AS_OF='2026-12-14T00:00:00+08:00'
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def probe(path,player):
    from tests.spots55 import table
    from poker_ai_pro.g54_offline_tree import evaluate
    from poker_ai_pro.retrieval58 import retrieve
    from copy import deepcopy
    r=table(9,'preflop')
    r['input_snapshot']['replay'].update(game='classic-squid',timestamp=AS_OF)
    r['input_snapshot']['state'].update(squid_remaining=6,squid_owners=['present']*2+['absent']*7)
    out={}
    named=deepcopy(r)
    named['input_snapshot']['replay']['reviewed_player_ids']={'5':player}
    for label,rec,db in [('base',r,None),('group',r,path),('known',named,path)]:
        q=evaluate(rec,history_db=db,samples=1024,seed=65)
        models=list(q['history_responses'].values())
        seat=q['ranges'][5]
        out[label]=dict(mass=seat['updated_mass'],models=sorted(seat['calibrated_models']),
            group_branches=sum(bool(x['chosen_group']) for x in models),
            personal_branches=sum(bool(x['chosen_personal']) for x in models),
            actions=[{k:a[k] for k in ('action','target','total_ev')} for a in q['actions']])
    checks=[retrieve(x,generalize=True,review=True,samples=40,seed=65) for x in (r,named)]
    assert all(q['level']=='L3' for q in checks)
    out['retrieval64_identity_invariant']=checks[0]==checks[1]
    for first,second in [('base','group'),('group','known')]:
        a,b=out[first]['actions'],out[second]['actions']
        assert [(x['action'],x['target']) for x in a]==[(x['action'],x['target']) for x in b]
        out[first+'_vs_'+second]=dict(changed=sum(x!=y for x,y in zip(a,b)),
            largest_abs_difference=max(abs(x['total_ev']-y['total_ev']) for x,y in zip(a,b)))
    return out

def assess(path):
    digest=sha(path)
    with closing(store.connect(path, read_only=True)) as db:
        db.execute('BEGIN')
        roster=db.execute("select distinct player_id from profile_roster where (sb,bb,mode)=(?,?,?)",GAME).fetchall()
        players=[x[0] for x in roster]
        hands=db.execute("select count(distinct hand_id) from profile_roster where (sb,bb,mode)=(?,?,?)",GAME).fetchone()[0]
        profiles=history_by_id(path,players,GAME,AS_OF,'',connection=db)
        states=Counter(x['status'] for x in profiles.values())
        assert 'LOOKUP_ERROR' not in states,states
        available=Counter()
        seen=Counter()
        for item in profiles.values():
            if item['status']!='PASSED_TO_ENGINE':continue
            for k in METRICS:
                slices=item['opportunity_series'].get(k,())
                if any(len(v)>=12 for pos,v in slices):
                    seen[k]+=1
                    if any(calibrated_tendency(item,k,pos,1/3 if k in ('vpip','pfr') else .5,lambda:None)
                           for pos,v in slices if len(v)>=12):
                        available[k]+=1
        audit={}
        raw=list(scan(path,GAME,AS_OF,'',connection=db,audit=audit))
        rows=[r for r in raw if response_models.training_allowed(r)]
        large=first_large_rows(rows)
        def describe(sub):
            return dict(hands=len({x['hand_id'] for x in sub}),opportunities=len(sub),
                        actions=Counter(x['action'] for x in sub),players=len({x['player_id'] for x in sub}))
        # Query reachability at historical context keys. In-sample only, never a prediction score.
        eligible=set()
        combos=set()
        group=personal=0
        for x in rows:
            key=tuple(x[k] for k in ('raise_number','active','position','prior_call','size','depth','player_id'))
            if key in combos:continue
            combos.add(key)
            a,b,c,d,e,f,g=key
            general,individual,_=response_levels(rows,kind=a,active=b,position=c,prior=d,size=e,depth=f,player=g)
            if general:group+=1
            if individual:
                assert general and all(row['player_id']!=g for row in general)
                personal+=1
                eligible.add(g)
        report=dict(game=GAME,as_of=AS_OF,sha256=digest,roster_hands=hands,identities=len(players),
          flow=audit['flow'],reject={k:len(v) for k,v in audit['excluded_hands'].items()},
          most_per_player=max(Counter(x['player_id'] for x in rows).values(),default=0),
          lookup_states=states,with_reveal=sum(bool(x.get('modeled_reveals')) for x in profiles.values()),
          at_least_12=seen,pass_calibration=available,
          responses=describe(rows),excluded=len(raw)-len(rows),first_large=describe(large),
          historical_keys=len(combos),keys_group=group,keys_personal=personal,players_personal=len(eligible))
        unknown=Counter()
        for hand in audit['excluded_hands'].get('dealt_or_seat_unknown',[]):
            roster=list(db.execute("select * from roster where hand_id=? and dealt is not 0",(hand,)))
            unknown['unconfirmed_dealt' if any(x['dealt']!=1 for x in roster) else 'missing_or_invalid_positions']+=1
        report['seating_review']=unknown
        candidates=sorted(((len(v),p) for p,item in profiles.items() for pos,v in
           item.get('opportunity_series',{}).get('vpip',[]) if pos is None and len(v)>=12 and
           calibrated_tendency(item,'vpip',None,1/3,lambda:None)),reverse=True)
        if candidates:
            report['probe']=probe(path,candidates[0][1])
    assert digest==sha(path)
    return report
if __name__=='__main__':
    report=assess(Path(sys.argv[1])/'poker_ai_pro_history.sqlite')
    print(report)
    Path('poker_ai_pro_reports/coverage65.json').write_text(json.dumps(report,indent=2))
