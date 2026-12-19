"""Offline tracing of the shipping training evaluator. No UI or platform access."""
import sys,json,sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory
from contextlib import closing
from collections import Counter
from unittest.mock import patch
from poker_ai_pro.history.response_models import GAME,training_allowed,scan,store
from poker_ai_pro.g54_conditioning import HandProfileSnapshot
from poker_ai_pro.offline_review.training_capture import TrainingAdvice
from tests.spots55 import table
from copy import deepcopy
from poker_ai_pro.retrieval58 import retrieve
CUTOFF='2026-12-14T00:00:00+08:00'

def spot(pid=None, street='preflop'):
    r=table(9,street)
    snap=r['input_snapshot']
    snap['state'].update(squid_remaining=5,squid_owners=['present']*3+['absent']*6)
    snap['replay'].update(game='classic-squid',timestamp=CUTOFF,reviewed_player_ids={'5':pid} if pid is not None else {})
    return r

def calculate(record,db=None,snapshot=None):
    c=TrainingAdvice()
    try:
        out=c.calculate(record,db,snapshot.db.serialize() if snapshot else None,snapshot.metadata() if snapshot else None)
        assert out['recommendation'] is None
        models=list(out['history_responses'].values())
        info=out['ranges'][5]
        return dict(ev={f"{x['action']}_{x['target']}":x['total_ev'] for x in out['actions']},
             group_uses=sum(x['simulated_uses'] for x in models if x['chosen_group']),
             personal_uses=sum(x['simulated_uses'] for x in models if x['chosen_personal']),
             profile=info['profile_status'],metrics=list(info['opportunities']),range_mass=info['updated_mass'],
             route=[x['action'] for x in info['route']])
    finally:c.close()

def eligible(view):
    return [r for r in scan(None,GAME,CUTOFF,'',connection=view.db) if training_allowed(r)]

def audit(path):
    with TemporaryDirectory() as tmp:
        local=Path(tmp)/'working.sqlite'
        with closing(store.connect(path,read_only=True)) as src,closing(sqlite3.connect(local)) as db:
            src.backup(db)
            db.execute('PRAGMA journal_mode=DELETE')
        view=HandProfileSnapshot().pin(local,'full',CUTOFF)
        try:
            rows=eligible(view)
            pid,n=Counter(x['player_id'] for x in rows).most_common(1)[0]
            assert pid is not None
            v={}
            v['no_database']=calculate(spot())
            v['unknown']=calculate(spot(),local,view)
            v['confirmed']=calculate(spot(pid),local,view)
            v['turn_unknown']=calculate(spot(None,'turn'),local,view)
            v['turn_confirmed']=calculate(spot(pid,'turn'),local,view)
            assert v['no_database']['range_mass']==v['unknown']['range_mass']
            assert v['unknown']['group_uses'] and v['no_database']['ev']!=v['unknown']['ev']
            assert v['confirmed']['range_mass']!=v['unknown']['range_mass'] and v['confirmed']['ev']!=v['unknown']['ev']
            assert not v['turn_confirmed']['group_uses'] and v['turn_confirmed']['route']==['call','check']
            a,b=[retrieve(spot(player),generalize=True,samples=16,seed=89,review=True) for player in (None,pid)]
            assert a['level']==b['level']=='L3' and a['math']==b['math'] and a['generalization']==b['generalization'] and a['review']==b['review']
            # Boundary probe only. Replace the response input, keeping the real range prior fixed.
            synthetic={}
            for count in (11,12):
                pool=[dict(rows[0],player_id=pid if i<count else (-3 if i<12 else -2),hand_id=20000+i,seq=1,
                           active=9,raise_number='first',size='>pot',prior_call=False,
                           position='UTG+1',depth='<=100bb',action='fold' if i<12 else 'call')
                      for i in range(36)]
                with patch('poker_ai_pro.g54_offline_tree.scan',return_value=pool):
                    synthetic[count]=calculate(spot(pid),local,view)
            assert not synthetic[11]['personal_uses'] and synthetic[12]['personal_uses']
            assert synthetic[11]['ev']!=synthetic[12]['ev'] and synthetic[11]['range_mass']==synthetic[12]['range_mass']
            hand=next(x['hand_id'] for x in rows if x['player_id']==pid)
            def change(status):
                with closing(sqlite3.connect(local)) as db,db:
                    db.execute("UPDATE hands SET review_status=? WHERE id=?",(status,hand))
            change('pending')
            view.pin(local,'before',CUTOFF)
            before=len(eligible(view))
            previous=calculate(spot(pid),local,view)
            change('verified')
            view.pin(local,'before',CUTOFF)
            assert len(eligible(view))==before and calculate(spot(pid),local,view)==previous
            view.pin(local,'next',CUTOFF)
            assert before<len(rows)==len(eligible(view)) and calculate(spot(pid),local,view)==v['confirmed']
            return dict(cutoff=CUTOFF,game=GAME,source='Temporary copy of read-only history. Synthetic snapshots, real TrainingAdvice.calculate, 400 draws. No capture or GUI.',
                training_opportunities=len(rows),training_hands=len({x['hand_id'] for x in rows}),max_player_opportunities=n,
                real_profile_contrasts=v,synthetic_scan_boundary=synthetic,
                refresh=dict(kind='Release one pending hand on a disposable database. No import transaction tested.',
                             prior=before,same_hand=before,next_hand=len(rows),ev_changed=previous['ev']!=v['confirmed']['ev']),
                offline_v64_identity_only_unchanged=True,
                limits='Uses are simulated branches, not historical samples. A changed estimate does not demonstrate improved prediction. Postflop response is generic.')
        finally:
            view.db.close()

if __name__=='__main__':
    assert __debug__
    result=audit(Path(sys.argv[1]))
    Path('poker_ai_pro_reports/audit65.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
    print(result['refresh'],result['training_hands'])

