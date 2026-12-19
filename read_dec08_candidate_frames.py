from dataclasses import asdict
from pathlib import Path
import cv2,json
from PIL import Image
from poker_ai_pro.replay_cues import ReplayVision
p=Path('poker_ai_pro_reports')
scan=json.loads((p/'v41_dec08_cardback_scan.json').read_bytes())
centers=sorted(set(scan['rising']+[11,66,141,775,818,887,1215,1596,1742,1760,1871,1888,2153]))
frames=sorted({i+j for i in centers for j in range(-3,3) if 0<=i+j<2160})
src=Path('live_recordings/20261208_012240_577d5758/video.mp4')
c=cv2.VideoCapture(str(src))
v=ReplayVision('h5-831',None,None,(0,0,834,1478),read_table_id=False,nickname_ocr=False)
out={}
for i in frames:
 c.set(1,i);ok,img=c.read();assert ok
 with Image.fromarray(cv2.cvtColor(img,cv2.COLOR_BGR2RGB)) as im:
  o=v.read(im,f'desktop:{i}','desktop',i*500_000_000)
 out[i]=asdict(o)
 (p/'v41_dec08_candidate_reads.json').write_text(json.dumps(out,ensure_ascii=False),encoding='utf8')
