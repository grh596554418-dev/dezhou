"""Fixed 400-draw A/B on the v68 disagreement frames with no clock-dependent refinement."""
from pathlib import Path
from contextlib import closing
import hashlib,json,sys
from accept67 import HandProfileSnapshot,ROOT,_hash
from build61 import iter_corrected
from poker_ai_pro.g54_offline_tree import evaluate
from poker_ai_pro.offline_review.unified69 import ranked

def run(root):
    if not __debug__:raise RuntimeError("Checks require assertions")
    db=root/'poker_ai_pro_history.sqlite'
    base=json.loads((ROOT/'replay68.json').read_bytes())
    assert hashlib.sha256(db.read_bytes()).hexdigest()==base['history_sha']
    focus={(r['session'],r['frame']):r for r in base['rows'] if r['policy']}
    results=[]
    for label,i,r in iter_corrected(root):
        if (label,i) not in focus:continue
        ref=focus[label,i]
        assert _hash(r)==ref['input_sha']
        v=HandProfileSnapshot().pin(db,ref['hand'],ref['timestamp'])
        with closing(v.db):
            for seed in (21,71,72):
                def calc(enabled):
                    return evaluate(r,samples=400,seed=seed,continuation=enabled,history_db=db,profile_snapshot=v)
                old,new=calc(False),calc(True)
                assert old['ranges']==new['ranges']
                menu=lambda q:[(a['action'],a['target']) for a in q['actions']]
                assert menu(old)==menu(new)
                def best(q):
                    a=ranked(q)[1][0]
                    return [a['action'],a['target'],a['total_ev']]
                f=new['future72']
                assert f.get('river_paths',0)>0
                if 'check_comparison' in f:
                    x=f['check_comparison']
                    check,=[a for a in new['actions'] if a['action']=='CHECK']
                    assert check['total_ev']==max(x['normal'],x['no_invest'])
                results.append(dict(session=label,frame=i,seed=seed,old=best(old),new=best(new),audit=f))
                print(i,seed,best(old)[:2],best(new)[:2],flush=True)
    assert len(results)==18
    (ROOT/'ab72.json').write_text(json.dumps(results,indent=1,allow_nan=False),encoding='utf8')
if __name__=='__main__':run(Path(sys.argv[1]))
