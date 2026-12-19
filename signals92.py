"""Run the actual fast reader over every source frame, preserving capture timestamps."""
from pathlib import Path
from replay60 import paths,cv2
from poker_ai_pro.fast90 import FastScan
from poker_ai_pro.calibration import REFERENCE_SIZE
from collections import Counter
from time import monotonic
import json,sys

def audit(root,label):
    source,meta,_=paths(root,label)
    camera=cv2.VideoCapture(str(source))
    scanner=FastScan()
    counts,reasons=Counter(),Counter()
    invalidations=gaps=updates=0
    elapsed=[]
    before=None
    start=monotonic()
    try:
        for i,row in enumerate(meta):
            ns=row['capture_ns']
            ok,image=camera.read()
            assert ok and row['frame']==i
            frame=cv2.resize(image,REFERENCE_SIZE,interpolation=cv2.INTER_AREA)
            result=scanner.read(None,ns,frame=frame,seq=i,source=label)
            counts[result['status']]+=1
            reasons[result['reason']]+=1
            invalidations+=int(result['clear'])
            updates+=int(result['refresh'])
            if before is not None and ns-before>=2_000_000_000:
                gaps+=1
                assert result['clear'],(i,result)
            if result['status']=='ok':
                assert result['pot']==result['collected']+sum(result['contributions'])
            elapsed.append(result['elapsed_ms'])
            before=ns
        assert not camera.read()[0]
    finally: camera.release()
    return dict(frames=len(meta),seconds=monotonic()-start,status=counts,reasons=reasons,
                updates=updates,clear=invalidations,gaps=gaps,p95_ms=sorted(elapsed)[int(.95*len(elapsed))])
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    cv2.setNumThreads(1)
    result={k:audit(Path(sys.argv[1]),k) for k in 'ab'}
    Path(sys.argv[2]).write_text(json.dumps(result,indent=1),encoding='utf8')
    print(result)
