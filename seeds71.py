"""Check sampling variation with the sample budgets saved in the panel run."""
import json,sys
from pathlib import Path
from contextlib import closing
from itertools import combinations
from build61 import iter_corrected
from accept67 import ROOT,_hash,HandProfileSnapshot
from poker_ai_pro.g54_offline_tree import evaluate
from poker_ai_pro.offline_review.unified69 import ranked

def run(root):
    if not __debug__:raise RuntimeError("Assertions required")
    db=root/'poker_ai_pro_history.sqlite'
    import hashlib
    assert hashlib.sha256(db.read_bytes()).hexdigest()==json.loads((ROOT/'replay68.json').read_bytes())['history_sha']
    refs={(r['session'],r['frame']):r for r in json.loads((ROOT/'accept71.json').read_bytes())['runs'] if r['status']=='ready'}
    controls=json.loads((ROOT/'accept70.json').read_bytes())
    out=[]
    for l,i,r in iter_corrected(root):
        ref=refs.get((l,i))
        if not ref:continue
        assert _hash(r)==controls[f'{l}{i}_21']['input']
        rep=r['input_snapshot']['replay']
        v=HandProfileSnapshot().pin(db,rep['hand_id'],rep['timestamp'])
        n=ref['n']
        pilot=[];final=[]
        with closing(v.db):
            for seed in (21,71,72):
                def sample(count):
                    q=evaluate(r,history_db=db,profile_snapshot=v,samples=count,seed=seed)
                    row=ranked(q)[1][0]
                    return [row['action'],row['target']]
                a=sample(400)
                b=sample(n) if n!=400 else a
                if seed==21:assert b==ref['top'][0]
                pilot.append(a);final.append(b)
        out.append(dict(session=l,frame=i,draws=n,pilot=pilot,final=final))
    assert len(out)==18
    for field in ('pilot','final'):
        print(field,sum(all(a==b for a,b in combinations(x[field],2)) for x in out),
              sum(a==b for x in out for a,b in combinations(x[field],2)))
    (ROOT/'seeds71.json').write_text(json.dumps(out,indent=1),encoding='utf8')
if __name__=='__main__':run(Path(sys.argv[1]))
