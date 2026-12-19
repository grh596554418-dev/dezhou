from pathlib import Path
import json,hashlib,sys,math
from collections import Counter
from contextlib import closing
from tempfile import TemporaryDirectory
from build61 import iter_corrected
from accept67 import HandProfileSnapshot,_hash
from poker_ai_pro.offline_review.training_capture import TrainingAdvice
from poker_ai_pro.base73 import digest
ROOT=Path(__file__).resolve().parent/'poker_ai_pro_reports'

def check(q):
    b=q['baseline']
    if b['level']=='blocked':
        assert all(a['total_ev'] is None for a in q['actions'])
        return
    if b['method']=='conditional_enumeration':
        assert q['enumeration']['enumerated_combos']==990
        return
    assert b['level']=='B' and not b['formal']
    rows=q['actions']
    m=b['payoff']
    assert len(rows)==len(m)==len({(r['action'],r['target']) for r in rows})
    p=b['solution']['policy']
    y=b['solution']['dual']
    assert all(abs(sum(w)-1)<1e-8 and min(w)>=-1e-10 for w in (p,y))
    lo=min(sum(t*x for t,x in zip(p,c,strict=True)) for c in zip(*m,strict=True))
    hi=max(sum(t*x for t,x in zip(y,r,strict=True)) for r in m)
    assert -1e-7<hi-lo<1e-6
    for i,a in enumerate(rows):
        assert math.isclose(a['total_ev'],m[i][0],abs_tol=1e-6) and p[i]==a['policy_weight']

def run(root):
    if not __debug__:raise RuntimeError('assertions required')
    db=root/'poker_ai_pro_history.sqlite'
    expected=json.loads((ROOT/'replay68.json').read_bytes())['history_sha']
    digest_db=lambda:hashlib.sha256(db.read_bytes()).hexdigest()
    assert digest_db()==expected
    refs=json.loads((ROOT/'accept70.json').read_bytes())
    output=[]
    with closing(TrainingAdvice()) as engine,TemporaryDirectory() as tmp:
        log=Path(tmp)/'audit.jsonl'
        for label,i,r in iter_corrected(root):
            key=f'{label}{i}_21'
            if key not in refs:continue
            h=_hash(r)
            assert h==refs[key]['input']
            snap=r['input_snapshot']
            rep=snap['replay']
            v=HandProfileSnapshot().pin(db,rep['hand_id'],rep['timestamp'])
            with closing(v.db):
                for _ in range(2):
                    text=engine.update(r,history_db=db,profile_snapshot=v)
                    if engine.pending:engine.job.result(timeout=12)
                    engine.log_rendered(log,i,text)
            assert engine.rendered and _hash(r)==h,(label,i,engine.decision)
            q,_=engine.rendered
            d=engine.decision
            b=q['baseline']
            check(q)
            assert b['input_sha256']==digest(snap) and d['text']==text
            assert (d['source']=='estimate')==bool(refs[key]['best'])
            if d['actions']:
                assert 1<=len(d['actions'])<=3
                assert d['actions'][0]['policy_weight']==max(b['solution']['policy'])
            ms=round(q['worker_timing_ms']['compute'],1)
            print(key,b['level'],ms,q['samples'],d['status'],flush=True)
            output.append(dict(key=key,street=q['street'],n=q['samples'],ms=ms,decision=d,future=q.get('future72'),
                history_branches=sum(bool(x['chosen_group']) for x in q['history_responses'].values()),baseline=b))
            engine.clear()
        entries=[json.loads(line) for line in log.read_bytes().splitlines()]
        assert len(entries)==len(output)==24
        for row,x in zip(output,entries):
            assert x['decision']==row['decision'] and x['baseline']==row['baseline']
    assert digest_db()==expected
    ms=sorted(x['ms'] for x in output)
    summary=dict(levels=Counter(x['baseline']['level'] for x in output),ms=[ms[11],ms[22],ms[-1]],
        over_2s=sum(t>=2000 for t in ms),overlap=sum(x['decision'].get('sampling_overlap') is True for x in output))
    print(summary)
    (ROOT/'accept74.json').write_text(json.dumps(dict(summary=summary,runs=output),indent=1,ensure_ascii=False,allow_nan=False),encoding='utf8')
if __name__=='__main__':run(Path(sys.argv[1]))
