"""Read every source frame and its timeline, exercising layout and room boundaries."""
from pathlib import Path
from replay60 import paths,cv2,H5_ENCODED_SIZE
from poker_ai_pro.replay_cues import REFERENCE_SIZE,RoomBoundary,table_geometry
from collections import Counter
from time import monotonic
import json,sys

def scan(root,label):
    start=monotonic()
    video,meta,_=paths(root,label)
    v=cv2.VideoCapture(str(video))
    counts=Counter()
    switches=[]
    room=RoomBoundary()
    last=None
    intervals=[]
    try:
        for i,row in enumerate(meta):
            ok,frame=v.read()
            if not ok or frame.shape[1::-1]!=H5_ENCODED_SIZE or row["frame"]!=i:
                raise ValueError((label,i,row["frame"],ok))
            ns=row["capture_ns"]
            if last is not None:
                if ns<=last: raise ValueError(("timestamp",label,i))
                intervals.append((ns-last)/1e6)
            last=ns
            crop=cv2.resize(frame,REFERENCE_SIZE,interpolation=cv2.INTER_AREA)
            geometry=table_geometry(crop)
            counts[geometry or "unknown"]+=1
            if geometry and room.changed(crop,geometry):
                switches.append(i)
        if v.read()[0]:raise ValueError("Extra frame")
    finally:v.release()
    return dict(frames=len(meta),layout=counts,room_change_signals=switches,
                gaps_over_2s=sum(t>2000 for t in intervals),max_gap_ms=max(intervals),
                elapsed_s=round(monotonic()-start,3))

if __name__=="__main__":
    cv2.setNumThreads(1)
    out={label:scan(Path(sys.argv[1]),label) for label in "ab"}
    print(str(out)[:420])
    Path(sys.argv[2]).write_text(json.dumps(out,indent=1),encoding='utf8')
