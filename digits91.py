"""Compare direct observations to archived corrected numeric fields. Not independent manual truth."""
from pathlib import Path
from replay60 import paths,cv2,Image,ReplayVision,H5_831,H5_ENCODED_SIZE
from build61 import iter_corrected
from collections import Counter
from time import perf_counter
import sys,json
from poker_ai_pro.live_panel_version import LIVE_PANEL_VERSION
def run(root):
    cv2.setNumThreads(1)
    start=perf_counter()
    counts={k:Counter() for k in ('pot','bet','stack')}
    problems={}
    rows={}
    records={(l,i):r['input_snapshot']['state'] for l,i,r in iter_corrected(root) if (l,i)!=('b',4931)}
    assert len(records)==407
    for l in 'ab':
        video,meta,_=paths(root,l)
        reader=ReplayVision(H5_831,None,None,(0,0,*H5_ENCODED_SIZE),read_table_id=False,nickname_ocr=False)
        v=cv2.VideoCapture(str(video))
        try:
            for label,i in sorted(records):
                if label!=l:continue
                assert v.set(1,i)
                ok,im=v.read();assert ok and int(v.get(1))==i+1
                with Image.fromarray(cv2.cvtColor(im,cv2.COLOR_BGR2RGB)) as pic:
                    o=reader.read(pic,f'desktop:{i}','desktop',meta[i]['capture_ns'])
                s=records[l,i];key=f'{l}{i}'
                targets={'pot.total':s['pot']}
                for j,occupied in enumerate(s['seats'],1):
                    if occupied is True:
                        for field,seq in [('bet','contributions'),('stack','stacks')]:
                            if s.get(seq):targets[f'seat.{j}.{field}']=s[seq][j-1]
                for k,want in targets.items():
                    if type(want)!=int:continue
                    f=o.fields.get(k)
                    got=f.value if f and f.confidence>=.78 else None
                    status='missing' if got is None else 'match' if got==want else 'different'
                    group='pot' if k=='pot.total' else k.split('.')[-1]
                    counts[group][status]+=1
                    if status!='match':problems[key+'.'+k]=[want,got]
                rows[key]=o.status
        finally:v.release()
    return dict(version=LIVE_PANEL_VERSION,seconds=perf_counter()-start,frames=len(rows),statuses=Counter(rows.values()),counts=counts,exceptions=problems)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    report=run(Path(sys.argv[1])); print(report['counts'],report['seconds'])
    Path(sys.argv[2]).write_text(json.dumps(report,indent=1),encoding='utf8')
