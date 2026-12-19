"""End-to-end offline audit of the training calculator. No GUI or history writes."""
import sys,json,hashlib
from pathlib import Path
from collections import Counter
from contextlib import closing
from copy import deepcopy
if '--baseline' in sys.argv:
    sys.path.insert(0,str(Path(sys.argv[2]).resolve()))
from audit65 import CUTOFF, GAME, HandProfileSnapshot, TrainingAdvice, spot
from tests.spots55 import _build
from poker_ai_pro.history import store,response_models
from poker_ai_pro.retrieval58 import _hash
ROOT=Path(__file__).resolve().parent/'poker_ai_pro_reports'

def example(n,street):
    if street=='preflop':return spot(None,street)
    order=[4,5,6,7,8,9,1,2,3]
    live=[2,3,4,5][:n]
    lines={'preflop':[(s,21 if s in live else None) for s in order]}
    for earlier in ['flop','turn']:
        if street==earlier:break
        lines[earlier]=[(s,0) for s in live]
    record=_build('profile67_'+str(n)+'_'+street,9,2,street,lines,dict.fromkeys(order,435))
    s=record['input_snapshot']
    s['state'].update(hero_cards=['Qc','Td'],visible_cards=['Qs','8c','4h','6c','3d'][:len(s['state']['visible_cards'])],
                      squid_remaining=5,squid_owners=['absent']*6+['present']*3)
    s['replay'].update(game='classic-squid',timestamp=CUTOFF)
    return record

def calculate(record,path,view):
    original=_hash(record)
    tool=TrainingAdvice()
    try:
        result=tool.calculate(record,path if view else None,view.db.serialize() if view else None,
                              view.metadata() if view else None)
        assert result['recommendation'] is None and _hash(record)==original
        return result
    finally: tool.close()

def numbers(q):
    return [[a['action'],a['target'],a['total_ev']] for a in q['actions']]

def examples():
    yield 'preflop',example(9,'preflop')
    for street in ('flop','turn','river'):
        for n in (2,4):
            yield street+str(n),example(n,street)

def baseline(path):
    assert Path(sys.modules['audit65'].__file__).resolve().parent==Path(sys.argv[2]).resolve()
    v=HandProfileSnapshot().pin(path,'one',CUTOFF)
    with closing(v.db):
        out={}
        for key,r in examples():
            q=calculate(r,path,v)
            fallback=calculate(r,path,None)
            assert q['street']=='preflop' or numbers(q)==numbers(fallback)
            out[key]=dict(key=_hash(r),with_db=numbers(q),no_db=numbers(fallback),ranges=_hash(q['ranges']))
    (ROOT/'baseline67.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__' and '--baseline' in sys.argv:
    baseline(Path(sys.argv[1])/'poker_ai_pro_history.sqlite')

def validate_scan(path,db):
    from poker_ai_pro.history.postscan67 import scan
    def fetch(source='',cutoff=CUTOFF):
        return list(scan(path,GAME,cutoff,source,connection=db))
    rows=fetch()
    assert rows and rows==fetch()
    assert not fetch(cutoff='1999-01-01T00:00:00Z')
    assert len(rows)==len({(r['hand_id'],r['seq']) for r in rows})
    cutoff=db.execute('select julianday(?)',(CUTOFF,)).fetchone()[0]
    me=store.resolve(db,'wepoker','Zoom11',suggest=False)['player_id']
    matched=0
    for row in rows:
        assert row['source_sha256'] and response_models.training_allowed(row) and row['as_of_julian']<cutoff
        assert row['player_id']!=me
        e=db.execute("""select e.kind,e.street,r.player_id,h.sb,h.bb,h.mode,s.sha256,h.legacy_source
               from events e join profile_hands h on h.id=e.hand_id join sources s on h.source_id=s.id
               join roster r on e.hand_id=r.hand_id and e.roster_ordinal=r.ordinal where e.hand_id=? and e.seq=?""",
              (row['hand_id'],row['seq'])).fetchone()
        assert e and tuple(e[:6])==(row['action'],row['street'],row['player_id'],*GAME)
        assert e['sha256'] not in response_models.HELD_OUT_SOURCES and e['legacy_source'] not in response_models.HELD_OUT_ALIASES
        assert row['street'] in ('flop','turn','river') and row['action'] in ('call','raise','fold')
        assert 2<=row['active']<=9 and row['raise_number'] in ('first','reraise')
        if db.execute('SELECT 1 FROM opponent_reveals WHERE hand_id=?',(row['hand_id'],)).fetchone():
            matched+=1
    sources={r['source_sha256'] for r in rows}
    for source in sources:
        subset=fetch(source)
        assert all(r['source_sha256']!=source for r in subset)
        assert {(x['hand_id'],x['seq']) for x in subset}<={(x['hand_id'],x['seq']) for x in rows}
    details={}
    for street in ('flop','turn','river'):
        sub=[r for r in rows if r['street']==street]
        details[street]=dict(hands=len({r['hand_id'] for r in sub}),opportunities=len(sub),
            actions=Counter(r['action'] for r in sub),hu=sum(r['active']==2 for r in sub),
            players=len({r['player_id'] for r in sub if r['player_id'] is not None}),
            max_individual=max(Counter(r['player_id'] for r in sub if r['player_id'] is not None).values(),default=0))
    return dict(streets=details,hands=len({r['hand_id'] for r in rows}),opportunities=len(rows),
        source_hashes=len(sources),with_reveal_record=matched,without_reveal_record=len(rows)-matched),rows

def check():
    assert __debug__
    path=Path(sys.argv[1])/'poker_ai_pro_history.sqlite'
    digest=lambda:hashlib.sha256(path.read_bytes()).hexdigest()
    before=digest()
    ref=json.loads((ROOT/'baseline67.json').read_bytes())
    v=HandProfileSnapshot().pin(path,'evaluation',CUTOFF)
    with closing(v.db):
        coverage,rows=validate_scan(path,v.db)
        print(coverage,flush=True)
        runs={}
        for key,r in examples():
            q=calculate(r,path,v)
            without=calculate(r,path,None)
            assert _hash(r)==ref[key]['key']
            assert numbers(without)==ref[key]['no_db'] and _hash(q['ranges'])==ref[key]['ranges']
            new,old=numbers(q),ref[key]['with_db']
            assert [x[:2] for x in new]==[x[:2] for x in old]
            differences=[[a[0],a[1],a[2]-b[2]] for a,b in zip(new,old) if a[2]!=b[2]]
            if key=='preflop':
                assert not differences
                continue
            report=list(q['history_responses'].values())
            used=[x for x in report if x['chosen_group'] and x['simulated_uses']]
            assert not any(x['chosen_personal'] for x in report)
            assert used or not differences
            assert all(a[0]!='ALL_IN' for a in differences)
            runs[key]=dict(group_branches=len(used),generic_branches=len(report)-len(used),
                ev_changes=differences,profile_example=used[:1])
            print(key,len(used),len(differences),flush=True)
        assert any(r['ev_changes'] for r in runs.values())
        reach={}
        from poker_ai_pro.history.postmix67 import mixes
        for street in ('flop','turn','river'):
            matching=set()
            opportunities=0
            for x in rows:
                if x['street']!=street:continue
                g,p,a=mixes(rows,street=street,kind=x['raise_number'],active=x['active'],position=x['position'],
                   prior=x['prior_call'],size=x['size'],depth=x['depth'],player=x['player_id'])
                assert 0<=g[0]<=.25 and 0<=p[0]<=.25
                if g[0]:opportunities+=1
                if p[0]:matching.add(x['player_id'])
            if street=="flop":matched_players=matching
            reach[street]=dict(group_contexts=opportunities,personal_identities=len(matching))
        print(reach)
        from unittest.mock import patch
        from poker_ai_pro.history import postmix67
        def population_only(data,**kwargs):
            return mixes(data,**dict(kwargs,player=None))
        probes=[]
        for player in sorted(matched_players):
            record=example(4,'flop')
            record['input_snapshot']['replay']['reviewed_player_ids']={'3':player}
            with patch.object(postmix67,'mixes',population_only):
                base=calculate(record,path,v)
            active=calculate(record,path,v)
            assert base['ranges']==active['ranges']
            use=[m for m in active['history_responses'].values() if m['chosen_personal'] and m['simulated_uses']]
            assert not any(m['chosen_personal'] for m in base['history_responses'].values())
            deltas=[(a[0],a[1],a[2]-b[2]) for a,b in zip(numbers(active),numbers(base)) if a[2]!=b[2]]
            probes.append(dict(personal_branches=len(use),profile_example=use[:1],ev_changes=deltas))
        print('confirmed identity probe',[(p['personal_branches'],p['ev_changes']) for p in probes])
        if matched_players:assert any(x['personal_branches'] and x['ev_changes'] for x in probes)
    assert digest()==before
    out=dict(db_sha256=before,as_of=CUTOFF,coverage=coverage,in_sample_reach=reach,runs=runs,confirmed=probes,
        scope='Synthetic decisions with real history, fixed 400 draws. No deployment accuracy or profit claim.')
    (ROOT/'accept67.json').write_text(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__' and '--baseline' not in sys.argv:
    check()
