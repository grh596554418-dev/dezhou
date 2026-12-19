"""Two genuine import transactions and a duplicate against a new temporary history."""
from coverage65 import GAME,sha,store,response_models as rm
from poker_ai_pro.history.replay_import import import_verified
from poker_ai_pro.g54_conditioning import HandProfileSnapshot,history_by_id
from tempfile import TemporaryDirectory
from pathlib import Path
from contextlib import closing
from datetime import datetime,timedelta,timezone
import json,sys

def check(source):
    before=sha(source)
    with TemporaryDirectory() as tmp:
        dest=Path(tmp)/'scratch.sqlite'
        with store.transaction(dest):pass
        with closing(store.connect(source,read_only=True)) as src:
            allowed={x['hand_id'] for x in rm.training_rows(src,'2026-12-14T00:00:00+08:00')}
            ids=[r[0] for r in src.execute("SELECT id FROM hands WHERE settlement_json IS NOT NULL AND review_status='verified' ORDER BY id") if r[0] in allowed]
        if len(ids)<2:raise ValueError('Need two importable hands')
        stamp=(datetime.now(timezone.utc)+timedelta(seconds=60)).isoformat()
        view=HandProfileSnapshot()
        def observe(key):
            db=view.pin(dest,key,stamp).db
            players=[x[0] for x in db.execute('select id from players')]
            rows=history_by_id(dest,players,GAME,stamp,'',connection=db)
            return dict(hands=db.execute('select count(*) from hands').fetchone()[0],
                eligible_seat_records=sum(v.get('eligible_records',0) for v in rows.values()),
                vpip_opportunities=sum(len(v) for x in rows.values() for pos,v in x.get('opportunity_series',{}).get('vpip',[]) if pos is None),
                response_opportunities=len(rm.training_rows(db,stamp)),
                candidates=len(rm.read(db,rm.CANDIDATE)),assessments=len(rm.read(db,rm.ASSESSMENT)))
        try:
            a=import_verified(source,dest,ids[:1])
            first=observe('hand1')
            b=import_verified(source,dest,ids[1:2])
            same=observe('hand1')
            after=observe('hand2')
            c=import_verified(source,dest,ids[:2])
            duplicate=observe('hand3')
            assert first==same and after==duplicate
            assert a['inserted']==b['inserted']==1 and c['skipped']==2
            assert after['response_opportunities']>first['response_opportunities'] and after['vpip_opportunities']>first['vpip_opportunities']
            assert after['candidates']>first['candidates'] and after['assessments']==0
        finally:
            if view.db:view.db.close()
    assert before==sha(source)
    return dict(source_sha256=before,scope='Temporary history only. Synthetic decision cutoff one minute after test start.',imports=[a,b,c],first=first,same_hand=same,next_hand=after,reimport=duplicate)
if __name__=='__main__':
    assert __debug__
    result=check(Path(sys.argv[1])/'poker_ai_pro_history.sqlite')
    print(result)
    Path('poker_ai_pro_reports/import65.json').write_text(json.dumps(result,indent=2))
