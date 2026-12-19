"""Re-read clips with a fresh tracker per group. Reuse the verified action route, not computed owners."""
from accept101 import *
from poker_ai_pro.live_g54 import LiveG54,RouteAction
from poker_ai_pro.state import StateTracker
from poker_ai_pro.seat_rules import positions_by_seat
from poker_ai_pro.participation86 import resolve
from types import SimpleNamespace

def sample(job):
    record,a,video,stamps=job
    p=record["input_snapshot"]["replay"]
    end=p['frame']
    start=end-len(stamps)+1
    frames=read((video,start,stamps))
    tracker=StateTracker(require_table_id=False,game="classic-squid",ante=p['ante'])
    for o in frames:
        s=tracker.apply(o)
    result=dict(session=a,frame=end,start=start,status=s.status,tracker=(tracker.squid_evidence86 or {}).get('reason'))
    if s.status!='ok' or not s.hero_to_act:return result
    seats=p['legal_rule_profile']['clockwise_dealt_seats']
    expected=8-s.squid_remaining-s.squid_owners[1:].count('present')
    assert expected in (0,1)
    pos=positions_by_seat(s.dealer,set(seats))
    with TemporaryDirectory() as td:
        live=LiveG54(Path(td)/'empty','3/6','classic-squid')
        q=live.evaluate(s,tracker=tracker,route=tuple(RouteAction(**e) for e in p['panel_route']),
              positions=pos,identities=(),source=p['source_sha256'],frame=end,
              log_path=Path(td)/'log.jsonl',scope='desktop',observation=o)
        result.update(ledger=q.get('ledger_status'),error=q.get('failure_reason') if q.get('ledger_status')!='READY' else None)
        if q.get('ledger_status')!='READY':return result
        x=q['input_snapshot']
        raw=x['state']['squid_owners']
        rep=x['replay']
        _,audit=resolve(SimpleNamespace(**x['state']),rep,seats,p['blinds'][1])
        result.update(raw=raw[0],reason=audit['reason'],proof='squid_proof101' in rep,
                      hero=1 in audit['holders'] if audit['status']=='verified' else None)
        if result['hero'] is not None:
            assert result['hero']==bool(expected)
            from poker_ai_pro.offline_review.panel import panel_payload
            from poker_ai_pro.offline_review.review import Review
            from poker_ai_pro.offline_review.readouts import ledger_badge,shown
            raw_payload=panel_payload(o,s,Review('live_capture'))
            shown_payload=ledger_badge(raw_payload,q)
            item=shown_payload['table_readings']['seats'][0]['squid']
            result['shown']=shown(item)
            assert result['shown']==('无（补）','有（补）')[expected],result
            assert item['raw']['value'] is None
    return result

def run(root):
    items,_,_=groups(root)
    ref=json.loads(Path('poker_ai_pro_reports/windows100.json').read_bytes())
    inputs={a:paths(root,a) for a in ['a','b']}
    tasks=[]
    for (m,record,_),r in zip(items,ref['runs'],strict=True):
        p=record['input_snapshot']['replay']
        if r['level']!='blocked' or len(p['legal_rule_profile']['clockwise_dealt_seats'])!=9:continue
        a=m['session']
        v,meta,_=inputs[a]
        i=max(0,next(x['frame'] for x in meta if x['hand']==p['hand_id'])-3)
        tasks.append((record,a,str(v),[x['capture_ns'] for x in meta[i:p['frame']+1]]))
    assert len(tasks)==17 and __debug__
    with ProcessPoolExecutor(max_workers=4) as pool:rows=list(pool.map(sample,tasks))
    return rows
if __name__=='__main__':
    r=run(Path(sys.argv[1]))
    print(Counter((x.get("ledger"),x.get('reason')) for x in r))
    Path(sys.argv[2]).write_text(json.dumps(r,indent=1),encoding='utf8')
