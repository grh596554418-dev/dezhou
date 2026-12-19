"""Decode a third historical recording using its manually reviewed start/settlement labels."""
from pathlib import Path
import json,sys,cv2
from poker_ai_pro.replay_cues import ReplayVision
from poker_ai_pro.audit import hash_file
from poker_ai_pro.state import StateTracker
from PIL import Image


def run(root,video):
    labels=json.loads((root/'poker_ai_pro_reports'/'multihand_boundary_labels.json').read_bytes())
    assert hash_file(video)==labels['source_sha256']
    start,end=labels['window']
    wanted={r[k] for r in labels['hands'] for k in ('start','end')}|{labels['next']['start']}
    expected=[(r['start'],r['dealer']) for r in labels['hands']+[labels['next']]]
    cap=cv2.VideoCapture(str(video))
    reader=ReplayVision('h5-831',None,None,(0,0,*labels['size']),nickname_ocr=False)
    tracker=StateTracker(require_table_id=False)
    seen=set()
    openings=[]
    signals={}
    examined=0
    try:
        fps=labels['fps']
        assert cap.get(cv2.CAP_PROP_FPS)==fps and cap.set(cv2.CAP_PROP_POS_FRAMES,start)
        for i in range(start,end+1):
            assert cap.grab()
            if i%5 and i not in (start,end) and min(abs(i-j) for j in wanted)>6:
                continue
            ok,bgr=cap.retrieve()
            assert ok and list(bgr.shape[:2][::-1])==labels['size'] and int(cap.get(1))==i+1
            with Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)) as frame:
                obs=reader.read(frame,f'{video}:{i}',str(video),round(i*1e9/fps))
            st=tracker.apply(obs)
            examined+=1
            if st.hand_id and st.hand_id not in seen:
                openings.append([i,st.dealer,st.street,getattr(st,'hand_start_kind',None)])
                seen.add(st.hand_id)
                print(openings[-1],flush=True)
            if i in wanted:
                signals[i]={k:obs.fields[k].value if k in obs.fields else None for k in ('dealer','pot.total','hand.settlement_banner')}
    finally:
        cap.release()
    return dict(sha=labels['source_sha256'],sampled=examined,expected=expected,starts=openings,
                aligned=[tuple(r[:2]) for r in openings]==expected,signals=signals,
                scope='Independent of the two replay recordings. Historical manually labelled regression clip, not unseen for model development. No nickname OCR.')


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    cv2.setNumThreads(1)
    r=run(Path(sys.argv[1]),Path(sys.argv[2]))
    print(r['sampled'],r['expected'],r['aligned'])
    Path(sys.argv[3]).write_text(json.dumps(r,indent=1),encoding='utf8')
