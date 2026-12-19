from pathlib import Path
import cv2,json
from PIL import Image,ImageDraw
from poker_ai_pro.h5_831 import hero_card_backs
path=Path('live_recordings/20261208_012240_577d5758/video.mp4')
out=Path('poker_ai_pro_reports')
capture=cv2.VideoCapture(str(path))
timeline=[]
streak=0
for i in range(2160):
 ok,img=capture.read();assert ok
 canvas=cv2.resize(img,(556,984),interpolation=cv2.INTER_AREA)
 timeline.append(hero_card_backs(canvas))
assert not capture.read()[0]
starts=[i for i,v in enumerate(timeline) if v and (i==0 or not timeline[i-1])]
print(starts)
for part in range(0,len(starts),10):
 selected=starts[part:part+10]
 sheet=Image.new('RGB',(len(selected)*112,4*215),'white');d=ImageDraw.Draw(sheet)
 for i,at in enumerate(selected):
  for j,offset in enumerate((-3,-1,0,2)):
   frame=max(0,at+offset)
   capture.set(1,frame);ok,img=capture.read();assert ok
   x,y=i*112,j*215
   sheet.paste(Image.fromarray(cv2.resize(img,(112,199))[:,:,::-1]),(x,y))
   d.text((x,y+200),str(frame),fill='black')
 sheet.save(out/f'v41_dec08_boundary_{part//10}.jpg')
(out/'v41_dec08_cardback_scan.json').write_text(json.dumps(dict(frame_count=len(timeline),backs=timeline,rising=starts)),encoding='utf8')
