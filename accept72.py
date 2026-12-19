"""Exercise actual TrainingAdvice worker using the two fixed v70 session prefixes."""
import sys,json,hashlib
from pathlib import Path
from contextlib import closing
from tempfile import TemporaryDirectory
from collections import Counter
from math import ceil
HERE=Path(__file__).resolve().parent
if __name__=='__main__' and len(sys.argv)>2:sys.path.insert(0,str(Path(sys.argv[2]).resolve()))
from build61 import iter_corrected
from accept67 import HandProfileSnapshot,_hash
from poker_ai_pro.offline_review.training_capture import TrainingAdvice
from poker_ai_pro.live_panel_version import LIVE_PANEL_VERSION
ROOT=HERE/'poker_ai_pro_reports'

def run(root):
    if not __debug__:raise RuntimeError('Use Python without -O')
    db=root/'poker_ai_pro_history.sqlite'
    baseline=json.loads((ROOT/'replay68.json').read_bytes())
    digest=lambda:hashlib.sha256(db.read_bytes()).hexdigest()
    assert digest()==baseline['history_sha']
    current=json.loads((ROOT/'accept70.json').read_bytes())
    results=[]
    with TemporaryDirectory() as tmp,closing(TrainingAdvice()) as engine:
        log=Path(tmp)/'log.jsonl'
        for label,i,r in iter_corrected(root):
            ref=current.get(f'{label}{i}_21')
            if not ref:continue
            assert _hash(r)==ref['input']
            rep=r['input_snapshot']['replay']
            snap=HandProfileSnapshot().pin(db,rep['hand_id'],rep['timestamp'])
            with closing(snap.db):
                for _ in range(2):
                    text=engine.update(r,history_db=db,profile_snapshot=snap,formal_enabled=False)
                    if engine.pending:engine.job.result(timeout=12)
                    engine.log_rendered(log,i,text)
            d=engine.decision
            assert text==d['text'] and engine.rendered
            q,_=engine.rendered
            assert _hash(q['ranges'])==ref['ranges'] and q['history_responses']
            assert _hash(r)==ref['input']
            if ref['best']:
                assert d['source']=='estimate' and d['actions']
                assert d['actions'][0]['total_ev']==max(x['total_ev'] for x in q['actions'])
            else:
                assert d['status']=='missing_total' and not d['actions']
            if LIVE_PANEL_VERSION==72:
                assert q['samples']==q['paired71']['samples']
                assert sum(x['count'] for x in q['all_in_branches'].values())==q['samples']
                if q['street'] in ('flop','turn'):
                    assert q.get('future72')
                assert all(a['total_ev'] is None or abs(a['total_ev']-a['chip_ev']-a['squid_ev'])<1e-6 for a in q['actions'])
            if LIVE_PANEL_VERSION==70:
                assert d.get('sampling_overlap')==ref['sampling_overlap']
            results.append(dict(session=label,frame=i,street=q['street'],n=q['samples'],
                  status=d['status'],old_overlap=ref['sampling_overlap'],overlap=d.get('sampling_overlap'),
                  top=[[x['action'],x['target']] for x in d['actions'][:1]],before=ref['best'],
                  ms=round(q['worker_timing_ms']['compute'],1),sampling=q.get('paired71'),future=q.get('future72'),actions=[[x['action'],x['target'],x['total_ev']] for x in q['actions']]))
            engine.update(None)
            assert not engine.decision['actions'] and engine.rendered is None
        logs=[json.loads(x) for x in log.read_bytes().splitlines()]
        assert len(results)==len(logs)==24
        for a,b in zip(results,logs):
            assert a['frame']==b['decision_frame'] and a['status']==b['decision']['status']
            assert b['text']==b['decision']['text'] and b['history_responses']
    assert digest()==baseline['history_sha']
    ms=sorted(r['ms'] for r in results)
    summary=dict(version=LIVE_PANEL_VERSION,p50=ms[11],p95=ms[22],maximum=max(ms),
       status=Counter(x['status'] for x in results),draws=Counter(x['n'] for x in results),
       uncertain=sum(x['overlap'] is True for x in results))
    print(summary)
    out='control72.json' if LIVE_PANEL_VERSION==71 else 'accept72.json'
    (ROOT/out).write_text(json.dumps(dict(summary=summary,runs=results),indent=1,allow_nan=False),encoding='utf8')
if __name__=='__main__':run(Path(sys.argv[1]))
