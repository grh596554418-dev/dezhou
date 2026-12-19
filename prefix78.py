"""Independent same-hand audit of four streets measured from snapshots of video B."""
from quality75 import run_pinned
from accept75 import iter_corrected,history_sha
from pathlib import Path
from math import comb,isclose
import sys,json


def run(root):
    db=root/'poker_ai_pro_history.sqlite'
    sha=history_sha(db)
    seen={}
    repeated=[]
    samples={}
    for l,i,r in iter_corrected(root):
        if l!='b' or i not in (3577,3601,3610,3619):
            continue
        q=run_pinned(r,db,seed=21,refine=False,samples=100)
        assert r['input_snapshot']['state']['hand_id']=='desktop:45'
        for seat,entry in q['ranges'].items():
            for step in entry['route']:
                key=(seat,step['sequence'],step['street'],step['action'])
                change=step['range_change']
                count={'preflop':0,'flop':3,'turn':4,'river':5}[step['street']]
                assert change['combos']==comb(50-count,2)
                for name in ('before_mass','after_mass'):
                    assert isclose(sum(change[name]),1) and min(change[name])>=0
                if key in seen:
                    assert change==seen[key],(i,key,change,seen[key])
                    repeated.append([i,*key])
                else:
                    seen[key]=change
                if count:
                    assert step['postflop']['board_count']==count
        samples[i]=dict(street=q['street'],opponents=len(q['ranges']))
    assert len(samples)==4 and repeated and history_sha(db)==sha
    return dict(samples=samples,compared=repeated,distinct=[(k,v) for k,v in seen.items()])


if __name__=='__main__':
    if not __debug__: raise RuntimeError('Assertions required')
    result=run(Path(sys.argv[1]))
    print(result['samples'],len(result['compared']),len(result['distinct']))
    Path(sys.argv[2]).write_text(json.dumps(result,indent=1),encoding='utf8')
