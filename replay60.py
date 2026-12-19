"""Offline video replay. Use the original frame order, source checksums and capture intervals."""
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import cv2,json,hashlib,sys,time
from PIL import Image
from poker_ai_pro.replay_cues import ReplayVision
from poker_ai_pro.calibration import H5_831,H5_ENCODED_SIZE
from poker_ai_pro.state import StateTracker
from poker_ai_pro.observation import Field
from poker_ai_pro.retrieval58 import retrieve
from copy import deepcopy

MARKS={'a':[(7,5),(9,6),(23,5),(29,4),(33,3),(40,2),(64,1),(137,2),(143,1)],
'b':[(3,5),(18,6),(34,5),(41,4),(54,3),(126,2),(130,1),(133,8),(135,7),(143,6),(169,5),(175,4),(198,3),(251,2),(265,1)]}

def read(job):
    cv2.setNumThreads(1)
    video,start,stamps=job
    vision=ReplayVision(H5_831,None,None,(0,0,*H5_ENCODED_SIZE),read_table_id=False,nickname_ocr=False)
    v=cv2.VideoCapture(video)
    assert v.set(1,start)
    obs=[]
    for i,ns in enumerate(stamps,start):
        ok,a=v.read()
        assert ok and int(v.get(1))==i+1
        with Image.fromarray(cv2.cvtColor(a,cv2.COLOR_BGR2RGB)) as frame:
            o=vision.read(frame,'desktop:'+str(i),'desktop',ns)
        obs.append(o)
    v.release()
    return obs

def paths(root,label):
    p,=(root/'poker_ai_pro_reports').glob('*v47_final_'+label)
    v=root/'live_recordings'/p.name.split('_full')[0]/'video.mp4'
    meta=list(map(json.loads,(p/'frames.jsonl').read_bytes().splitlines()))
    assert hashlib.sha256(v.read_bytes()).hexdigest()==meta[0]['source_sha256']
    logs={r['input_snapshot']['replay']['frame']:r for r in map(json.loads,(p/'panel.p2g54.jsonl').read_bytes().splitlines()) if r['ledger_status']=='READY'}
    return v,meta,logs

def run(root,label,pool):
    v,meta,logs=paths(root,label)
    stamp=[r['capture_ns'] for r in meta]
    assert all(y>x for x,y in zip(stamp,stamp[1:]))
    truth={idx:next(val for end,val in MARKS[label] if j<end) for j,idx in enumerate(sorted(logs))}
    tracker=StateTracker(require_table_id=False)
    stats=Counter()
    items=[]
    jobs=[(str(v),i,stamp[i:i+100]) for i in range(0,len(stamp),100)]
    for chunk in pool.map(read,jobs):
        for o in chunk:
            i=stats['decoded']
            assert o.frame_id=='desktop:'+str(i)
            stats['decoded']+=1
            st=tracker.apply(o)
            count=o.fields.get('squid.remaining',Field())
            if count.value is not None:stats['counter_read']+=1
            if i not in logs:continue
            stats['decisions']+=1
            row=logs[i]
            old=row['input_snapshot']['state']
            val=truth[i]
            for tag,y in [('old',old['squid_remaining']),('vision',count.value),('state',st.squid_remaining)]:
                stats[tag+('_blank' if y is None else '_right' if y==val else '_wrong')]+=1
            items.append(dict(frame=i,expected=val,previous=old['squid_remaining'],vision=count.value,
                reason=count.reason,state=st.squid_remaining,owners=st.squid_owners,hand=st.hand_id,
                same_hand=old['hand_id']==st.hand_id,status=st.status,
                action=o.fields.get('hero.to_act',Field()).value,seat1=o.fields.get('squid.seat.1',Field()).reason))
    print(label,stats,flush=True)
    return dict(stats=stats,items=items)
if __name__=='__main__':
    root=Path(sys.argv[1])
    with ProcessPoolExecutor(max_workers=9) as pool:
        for label in 'ab':
            result=run(root,label,pool)
            Path('replay60_'+label+'.json').write_text(json.dumps(result,ensure_ascii=False),encoding='utf8')
