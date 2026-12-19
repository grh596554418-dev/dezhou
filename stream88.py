"""Bounded continuous file-fed capture/recording check. No actual desktop or production writes."""
from pathlib import Path
from unittest.mock import patch
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from time import perf_counter_ns as now,sleep
import sys,json,math
from collections import Counter
from replay60 import paths,cv2,ReplayVision,H5_831,H5_ENCODED_SIZE
from poker_ai_pro.offline_review import capture84
from poker_ai_pro.offline_review.live_recording import LiveRecording
from poker_ai_pro.state import StateTracker
from poker_ai_pro.roi85 import CACHE

class Feed:
    def __init__(self,video):
        self.video=cv2.VideoCapture(str(video))
        self.video.set(1,100)
    def grab(self,box):
        ok,frame=self.video.read()
        if not ok: raise RuntimeError('End of source')
        return SimpleNamespace(size=frame.shape[1::-1],rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB).tobytes())
    def close(self):self.video.release()

def check(root,seconds):
    cv2.setNumThreads(1)
    video=paths(root,'b')[0]
    vis=ReplayVision(H5_831,None,None,(0,0,*H5_ENCODED_SIZE),read_table_id=False,nickname_ocr=False)
    tracker=StateTracker(require_table_id=False,game='classic-squid',ante=3)
    blanks=[SimpleNamespace(raw=None,name=None,manual=False)]*9
    seen=[]; age=[]; results=Counter()
    with TemporaryDirectory() as tmp, patch.object(capture84,'_open_mss',lambda:Feed(video)):
        rec=LiveRecording(Path(tmp))
        cam=capture84.DesktopCapture(lambda:(0,0,*H5_ENCODED_SIZE),interval_ms=100).start()
        start=now()
        try:
            while now()-start<seconds*10**9:
                item=cam.poll()
                if not item:
                    sleep(.008);continue
                i,t,im,source,_=item
                with im:
                    assert i==len(seen) and (not seen or seen[-1]<t)
                    rec.capture(im,t,blanks)
                    obs=vis.read(im,f'desktop:{i}',source,t)
                    state=tracker.apply(obs)
                    results[state.status]+=1
                    seen.append(t);age.append((now()-t)/1e6)
        finally:
            cam.close()
            rec.close()
        elapsed=(now()-start)/1e9
        assert cam.wait_closed(3) and len(seen)>0
        stats=cam.stats()
        assert stats['error'] is None and not stats['queued']
        assert stats['delivered']==len(seen)==stats['captured']-stats['dropped']
        assert [json.loads(row)[0] for row in rec.video.with_name("frames.jsonl").read_text(encoding='utf8').splitlines()]==seen
        v=cv2.VideoCapture(str(rec.video));count=0
        try:
            while v.read()[0]: count+=1
        finally:v.release()
        assert count==len(seen)
        return dict(scope='File B from frame 100 at 10 Hz through background capture, recording, vision and state. No actual desktop, UI or solver.',elapsed_s=elapsed,stats=stats,decoded=count,state=results,over2s=sum(a>=2000 for a in age),p95_ms=sorted(age)[math.ceil(len(age)*.95)-1],cache=CACHE.stats())

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    data=check(Path(sys.argv[1]),int(sys.argv[3]) if len(sys.argv)>3 else 120)
    print(str(data)[:450])
    Path(sys.argv[2]).write_text(json.dumps(data,indent=1),encoding='utf8')
