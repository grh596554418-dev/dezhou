"""Re-bind verified historical ledgers to contemporaneous images. Never feed later frames."""
from pathlib import Path
from copy import deepcopy
from dataclasses import replace
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from tempfile import TemporaryDirectory
import json,sys
from replay82 import (groups, paths, read, verify_matrix, verify_strategy, digest, actions,
    TrainingAdvice, HandProfileSnapshot, history_sha, LIVE_PANEL_VERSION)
from windows75 import bind_input,TableState
from poker_ai_pro.squid_proof101 import capture,validate
from poker_ai_pro.observation import Field

def attach(record,obs):
    snapshot=record['input_snapshot']
    st=snapshot['state']
    s=TableState(**{k:tuple(v) if isinstance(v,list) else v for k,v in st.items()})
    p=snapshot['replay']
    seats=bind_input(s,p).ledger.dealt
    before=digest(record)
    trial=capture(s,p,obs,seats)
    assert digest(record)==before and trial.get("observed_squid")==p["observed_squid"]
    proof=validate(s,trial,seats)
    raw=tuple(st['squid_owners'] or ())
    if proof:
        assert len(seats)==9 and raw[0] is None and len(raw)==9
        observed=[obs.fields[f"squid.seat.{k}"].value for k in range(2,10)]
        assert tuple(observed)==raw[1:] and set(observed)<={'absent','present'}
        n=obs.fields['squid.remaining'].value
        assert n==st["squid_remaining"]
        missing=8-n-observed.count("present")
        assert missing in (0,1) and proof["value"]==("absent","present")[missing]
        assert tuple(proof["owners"])==(proof["value"],*raw[1:])
    return s,seats,trial,proof

def controls(s,seats,p,o):
    counter=0
    for key,field in [('squid.seat.2',Field()),('squid.seat.1',Field()),
            ('squid.remaining',Field()),('identity.room_change',Field(True,1.)),
            ('hand.settlement_banner',Field(True,1.)),('hand.squid_settlement_animation',Field(True,1.)),
            ('seat.9.not_dealt',Field(True,1.)),('squid.seat.6',replace(o.fields['squid.seat.6'],confidence=.1))]:
        f=replace(o,fields={**o.fields,key:field})
        assert not validate(s,capture(s,p,f,seats),seats),key
        counter+=1
    for f in (replace(o,frame_id='desktop:wrong'),replace(o,status='lobby')):
        assert not validate(s,capture(s,p,f,seats),seats)
        counter+=1
    return counter

def replay(job):
    (meta,record,db),old,video,stamp=job
    snap=record["input_snapshot"]
    p=snap['replay']
    frame=meta['last_frame']
    assert meta['input']==old['input']==digest(snap) and p['frame']==frame
    obs,=read((video,frame,[stamp]))
    s,seats,trial,proof=attach(record,obs)
    rejected=0
    if proof:
        rejected=controls(s,seats,p,obs)
        assert old['level']=='blocked'
        record=deepcopy(record)
        record['input_snapshot']['replay']=json.loads(json.dumps(trial))
    new=record['input_snapshot']
    checksum=digest(new)
    dbsnap=HandProfileSnapshot().pin(db,p['hand_id'],p['timestamp'])
    with closing(dbsnap.db),closing(TrainingAdvice(clock=lambda:0.)) as ui,TemporaryDirectory() as tmp:
        def update():return ui.update(record,history_db=db,profile_snapshot=dbsnap)
        text=update()
        if ui.pending:
            ui.job.result(timeout=120)
            text=update()
        assert ui.rendered is not None,(frame,ui.decision)
        q,_=ui.rendered
        base=q['baseline']
        assert base['input_sha256']==checksum==digest(new)
        verification=verify_strategy(q,require_baseline=True,snapshot=new)
        log=Path(tmp)/'events.jsonl'
        ui.log_rendered(log,frame,text)
        row,=map(json.loads,log.read_bytes().splitlines())
        assert row['decision']==ui.decision and row['text']==text and row['decision_frame']==frame
        assert row['baseline']==base
        first=actions(ui.decision['actions'])[:1]
        if proof:
            assert verification['status']=='verified' and base['level']=='B' and ui.decision['status']=='ready'
            assert base['squid79']['hero_holds']==(proof['value']=='present')
            assert row.get('squid_proof101')==new['replay']['squid_proof101']
            assert '补证' in row['squid_view79']['summary']
            assert base['squid86']['recovery101'] and base['settlement95']['recovery101']
        else:
            assert checksum==old['input'] and base['level']==old['level']
            assert ui.decision['status']==old['status']
            if old['level']!='blocked':assert verification['status']=='verified' and first
            if old['level']=='blocked':assert row['actions']==[] and not first
        assert digest(snap)==old['input']
    return dict(key=meta['session']+str(meta['first_frame']),frame=frame,old=old['input'],new=checksum,
                level=base['level'],badge=proof['value'] if proof else None,controls=rejected,
                lp=verify_matrix(q),status=verification['status'],first=first,log=True,street=s.street,confidence=(row['decision'].get('confidence') or {}).get('label'),stability=(row['decision'].get('ev95') or {}).get('stability110'),new_payoff=digest(base.get('payoff')))

def run(root,workers=4):
    if not __debug__:raise RuntimeError('Run with checks enabled')
    ref=json.loads(Path('poker_ai_pro_reports/windows100.json').read_bytes())
    db=root/'poker_ai_pro_history.sqlite'
    assert history_sha(db)==ref['history_sha']
    jobs,rejected,_=groups(root)
    assert rejected==ref['rejected']
    videos={a:paths(root,a) for a in ['a','b']}
    tasks=[]
    for job,r in zip(jobs,ref['runs'],strict=True):
        v,m,_=videos[r['session']]
        f=r['last_frame']
        assert m[f]['frame']==f and m[f]['hand']==job[1]['input_snapshot']['replay']['hand_id']
        tasks.append((job,r,str(v),m[f]['capture_ns']))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows=list(pool.map(replay,tasks))
    assert history_sha(db)==ref['history_sha']
    return dict(version=LIVE_PANEL_VERSION,groups=len(rows),levels=Counter(r['level'] for r in rows),
        badges=Counter(r['badge'] or 'unchanged' for r in rows),controls=sum(r['controls'] for r in rows),
        max_error=max(r['lp'] or 0 for r in rows),rows=rows)
if __name__=='__main__':
    report=run(Path(sys.argv[1]))
    ref=json.loads(Path('poker_ai_pro_reports/accept101.json').read_bytes())
    for k in ('groups','levels','badges','controls'):
        assert report[k]==ref[k]
    assert report['max_error']<1e-6
    changes=[]
    for x,y in zip(ref['rows'],report['rows'],strict=True):
        for k in ('key','frame','old','new','level','badge','controls','status','log','street'):
            assert x[k]==y[k],(x['key'],k)
        if x['first']!=y['first']:
            assert x['first'] and y['first']
            changes.append([x['key'],x['first'],y['first']])
    report['changes']=changes
    print({k:v for k,v in report.items() if k!='rows'})
    Path(sys.argv[2]).write_text(json.dumps(report,indent=1),encoding='utf8')
