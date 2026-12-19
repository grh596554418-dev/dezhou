from pathlib import Path
import json,sys,hashlib
from tempfile import TemporaryDirectory
from contextlib import closing
from collections import Counter
from build61 import iter_corrected
from accept67 import ROOT,HandProfileSnapshot,_hash
from poker_ai_pro.offline_review.training_capture import TrainingAdvice

def run(root):
    if not __debug__:raise RuntimeError('Use Python without -O')
    db=root/'poker_ai_pro_history.sqlite'
    baseline=json.loads((ROOT/'replay68.json').read_bytes())
    digest=lambda:hashlib.sha256(db.read_bytes()).hexdigest()
    assert digest()==baseline['history_sha']
    current=json.loads((ROOT/'accept70.json').read_bytes())
    refs={(x['session'],x['frame']):x for x in baseline['rows']}
    pre={('a',13),('a',312),('b',16),('b',126)}
    results=[]
    with TemporaryDirectory() as tmp,closing(TrainingAdvice()) as engine:
        log=Path(tmp)/'log.jsonl'
        for label,i,r in iter_corrected(root):
            ref=refs.get((label,i))
            if not ref and (label,i) not in pre:continue
            if not ref:
                rep=r['input_snapshot']['replay']
                ref=dict(hand=rep['hand_id'],timestamp=rep['timestamp'],input_sha=_hash(r))
            assert _hash(r)==ref['input_sha']
            snap=HandProfileSnapshot().pin(db,ref['hand'],ref['timestamp'])
            with closing(snap.db):
                for _ in range(2):
                    text=engine.update(r,history_db=db,profile_snapshot=snap,formal_enabled=False)
                    if engine.pending:engine.job.result(timeout=12)
                    engine.log_rendered(log,i,text)
            d=engine.decision
            assert text==d['text'] and '正式策略' not in text
            new=current[f'{label}{i}_21']
            assert new['input']==ref['input_sha']
            assert d.get('sampling_overlap')==new['sampling_overlap']
            if (label,i) in pre and i in (13,16):
                assert d['status']=='missing_total' and not d['actions'],d
            elif (label,i) in pre:
                assert d['source']=='estimate' and 1<=len(d['actions'])<=3 and '估算' in text, (label,i,d)
            elif ref['total_available']:
                values=[[a['action'],a['target'],a['total_ev']] for a in new['rows']]
                expected=sorted(values,key=lambda x:(-x[2],x[0]!='CHECK'))[:3]
                assert d['source']=='estimate' and '估算' in text
                assert [[x['action'],x['target'],x['total_ev']] for x in d['actions']]==expected
            else:
                assert d['status']=='missing_total' and d['actions']==[]
            results.append(dict(session=label,frame=i,street=r['input_snapshot']['state']['street'],status=d['status'],source=d['source'],overlap=d.get('sampling_overlap'),count=len(d['actions'])))
            engine.update(None)
            assert not engine.decision['actions'] and engine.rendered is None
        logs=[json.loads(x) for x in log.read_bytes().splitlines()]
        assert len(results)==len(logs)==len(refs)+len(pre)
        for a,b in zip(results,logs):
            assert a['frame']==b['decision_frame'] and a['status']==b['decision']['status']
            assert b['response_model']=='contextual_v70' and b['text']==b['decision']['text'] and b['history_responses']
    assert digest()==baseline['history_sha']
    print(Counter(x['status'] for x in results))
    (ROOT/'panel70.json').write_text(json.dumps(results,indent=2),encoding='utf8')
if __name__=='__main__':run(Path(sys.argv[1]))


