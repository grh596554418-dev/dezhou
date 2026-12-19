from pathlib import Path
from replay60 import paths,cv2,Image
from build61 import iter_corrected
from poker_ai_pro.fast90 import FastScan
from collections import Counter
import json,time,sys
root=Path(sys.argv[1]);cv2.setNumThreads(1)
records={(l,i):r['input_snapshot']['state'] for l,i,r in iter_corrected(root) if (l,i)!=('b',4931)}
counts=Counter();err=[];duration=[];start=time.monotonic()
for l in 'ab':
 scanner=FastScan()
 video,meta,_=paths(root,l)
 v=cv2.VideoCapture(str(video))
 try:
  for lab,i in sorted(records):
   if lab!=l:continue
   v.set(1,i);ok,im=v.read();assert ok and v.get(1)==i+1
   with Image.fromarray(cv2.cvtColor(im,cv2.COLOR_BGR2RGB)) as pic:
    r=scanner.read(pic,meta[i]['capture_ns'],seq=i)
   counts[r['status']]+=1;duration.append(r['elapsed_ms'])
   if r['status']=='ok':
    s=records[l,i]
    if r['pot']!=s['pot'] or tuple(r['contributions'])!=tuple(s['contributions']):
     err.append([l,i,r['pot'],s['pot'],r['contributions'],s['contributions']])
 finally:v.release()
out=dict(counts=counts,errors=err,ms_p95=sorted(duration)[386],seconds=time.monotonic()-start)
print(counts,len(err),str(err)[:180],out['ms_p95'],out['seconds'])
Path(sys.argv[2]).write_text(json.dumps(out,indent=1),encoding='utf8')
