"""Audit legacy evidence on an unchanged read-only history. Never approve new data at runtime."""
from pathlib import Path
from contextlib import closing
from collections import Counter
import sys,json,hashlib
from coverage65 import GAME,AS_OF,store,scan,sha,response_models,first_large_rows,response_levels
from poker_ai_pro.history import approved66
from poker_ai_pro.seat_rules import PREFLOP_POSITIONS
from poker_ai_pro.history.recovery66 import recover
ROOT=Path(__file__).resolve().parent/'poker_ai_pro_reports'

def source(db,i):
    h=db.execute('SELECT h.*,s.sha256 FROM profile_hands h JOIN sources s ON s.id=h.source_id WHERE h.id=?',(i,)).fetchone()
    rs=list(db.execute('SELECT * FROM roster WHERE hand_id=? ORDER BY ordinal',(i,)))
    es=list(db.execute("SELECT * FROM events WHERE hand_id=? AND street='preflop' ORDER BY seq",(i,)))
    return h,rs,es

def inspect(db,h,rs,es):
    d=json.loads(h['raw_json'])
    acts=[x for x in d['actions'] if x['street']=='preflop']
    assert acts==[json.loads(x['raw_json']) for x in es]
    roster={x['ordinal']:x for x in rs}
    assert len(roster)==len({x['player_id'] for x in rs})==len(d['hand_players'])
    unmatched=set()
    direct={}
    for e,original in zip(es,acts):
        i=e['roster_ordinal']
        assert original['is_inferred']==0 and original['action']==e['kind'] and e['provenance']=='imported'
        assert d['hand_players'][i-1]['player_id']==original['player_id']
        identity=store.resolve(db,'wepoker',original['raw_name'],suggest=False)
        if not identity or identity['player_id']!=roster[i]['player_id']:unmatched.add(i)
        if e['kind'] in ('raise','bet','allin','fold','call','check'):
            direct.setdefault(i,e['seq'])
    assert set(direct)==set(roster)
    assert list(direct)[-2:]==[e['roster_ordinal'] for e in es[:2]]
    order=(*PREFLOP_POSITIONS[len(rs)],'BTN','SB','BB')
    roles=dict(zip(direct,order,strict=True))
    assert all(not x['position'] or roles[x['ordinal']]==x['position'] for x in rs)
    return roles,dict(first_voluntary_or_fold=direct,unresolved_name_ordinals=sorted(unmatched))
    
def ledger(players,events,roles,original):
    """Replay seat rotation separately and check normalized delta or target against original."""
    assert {x['ordinal']:x['position'] for x in players}==roles
    assert all(x['dealt']==1 and x['seat'] is None for x in players)
    assert len(events)==len(original)
    order=list(roles)
    pending=order[:]
    active=set(order)
    paid=Counter()
    high=0
    raises=0
    expected=[]
    for j,(e,o) in enumerate(zip(events,original)):
        who=e['roster_ordinal']
        k=e['kind']
        assert (e['seq'],who,k)==(o['seq'],o['roster_ordinal'],o['kind'])
        if j<2:
            assert k=='blind' and who==order[j-2] and e['amount']==3*(j+1)
            high=paid[who]=e['amount']
            continue
        assert who==pending.pop(0) and len(active)>1
        prev=paid[who]
        if raises and prev<high:
            expected.append((e['seq'],roles[who],k,high-prev,high,len(active)))
        if k=='fold':active.remove(who)
        elif k=='check':assert prev==high
        else:
            v=e['amount']
            if k=='call':
                assert v==high-prev>0 and int(o['raw_amount']) in (high,v)
                paid[who]=high
            else:
                assert k=='raise' and v>high and int(o['raw_amount']) in (v,v-prev)
                high=paid[who]=v
                raises+=1
                idx=order.index(who)
                pending=[a for a in order[idx+1:]+order[:idx] if a in active]
    assert not pending or len(active)==1
    return expected

def stats(rows):
    return dict(hands=len({x['hand_id'] for x in rows}),opportunities=len(rows),actions=Counter(x['action'] for x in rows),
        largest_individual=max(Counter(x['player_id'] for x in rows).values(),default=0))
def analyze(db,preview):
    previous={}
    old=list(scan(None,GAME,AS_OF,'',previous,connection=db,recover_legacy=False))
    ids=previous['excluded_hands']['dealt_or_seat_unknown']
    assert len(ids)==129
    report=[]
    keys=[]
    expected={}
    for i in ids:
        h,rs,es=source(db,i)
        roles,info=inspect(db,h,rs,es)
        key=approved66.fingerprint(h,rs,es)
        item=dict(hand=i,reference=h['external_key'],fingerprint=key,**info)
        report.append(item)
        if info['unresolved_name_ordinals']:
            item['status']='name_conflict'
            continue
        try:
            players,actions,evidence=recover(h,rs,es)
        except ValueError as e:
            item['status']=str(e)
            continue
        expected[i]=ledger(players,actions,roles,es)
        item.update(status='approved',positions=roles,note_evidence=evidence['notes'],preflop_before_returns=evidence['preflop_gross'],opportunities=len(expected[i]),
            wagers=[[e['seq'],e['kind'],e['amount']] for e in actions if e['kind'] in ('call','raise')])
        keys.append(key)
    raw=json.dumps(sorted(keys),indent=2).encode()
    digest=hashlib.sha256(raw).hexdigest()
    print('ledger',len(keys),'opportunities',sum(map(len,expected.values())),Counter(x['status'] for x in report),digest)
    if preview:
        Path('proposed66.json').write_bytes(raw)
        return
    assert raw==approved66.ASSET.read_bytes() and digest==approved66.EXPECTED
    flow={}
    now=list(scan(None,GAME,AS_OF,'',flow,connection=db))
    assert old==[r for r in now if r['hand_id'] not in ids]
    new=[r for r in now if r['hand_id'] in ids]
    assert len({(r['hand_id'],r['seq']) for r in now})==len(now)
    for i,want in expected.items():
        got=[(r['seq'],r['position'],r['action'],r['faced'],r['raise_to'],r['active']) for r in new if r['hand_id']==i]
        assert got==want,(i,got,want)
    assert len(new)==sum(map(len,expected.values()))
    assert flow['flow']['closed_valid_preflop_hands']==previous['flow']['closed_valid_preflop_hands']+len(keys)
    assert not any(r['hand_id'] in ids for r in scan(None,GAME,AS_OF,h['sha256'],connection=db))
    assert not any(r['hand_id'] in ids for r in scan(None,GAME,'2000-01-01T00:00:00Z','',connection=db))
    train=lambda rows:[x for x in rows if response_models.training_allowed(x)]
    assert [x for x in old if not response_models.training_allowed(x)]==[x for x in now if not response_models.training_allowed(x)]
    pool=train(now)
    individuals=set()
    for r in pool:
        group,personal,_=response_levels(pool,kind=r['raise_number'],active=r['active'],position=r['position'],prior=r['prior_call'],size=r['size'],depth=r['depth'],player=r['player_id'])
        if personal:
            assert not any(t['player_id']==r['player_id'] for t in group)
            individuals.add(r['player_id'])
    result=dict(cutoff=AS_OF,manifest_sha256=digest,original=previous['flow'],after=flow['flow'],
        prior=stats(train(old)),current=stats(pool),first_large=stats(first_large_rows(pool)),new=stats(new),
        players_reaching_personal_branch_in_historical_contexts=len(individuals),statuses=Counter(x['status'] for x in report))
    print(result)
    return dict(summary=result,hands=report)
if __name__=='__main__':
    assert __debug__
    path=Path(sys.argv[1])/'poker_ai_pro_history.sqlite'
    before=sha(path)
    with closing(store.connect(path,read_only=True)) as db:
        db.execute('BEGIN')
        result=analyze(db,'--preview' in sys.argv)
    assert before==sha(path)
    if result:
        result['source_sha256']=before
        (ROOT/'recovery66.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf8')
