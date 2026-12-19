from pathlib import Path
import cv2,json
from poker_ai_pro.h5_831 import table_geometry,white_number,COMPACT_TOTAL,COMPACT_BASE,TOTAL,BASE,crop,hero_card_backs
src='live_recordings/20261208_012240_577d5758/video.mp4'
cap=cv2.VideoCapture(src)
rows=[]
for frame in range(2160):
 ok,bgr=cap.read();assert ok
 canvas=cv2.resize(bgr,(556,984),interpolation=cv2.INTER_AREA)
 layout=table_geometry(canvas)
 total,base=(COMPACT_TOTAL,COMPACT_BASE) if layout=='compact' else (TOTAL,BASE)
 y=408 if layout=='compact' else 425
 counts=[int((canvas[y:y+32,x:x+35].min(axis=2)>180).sum()) for x in (158,206,254,302,350)]
 rows.append(dict(frame=frame,layout=layout,raw_total=white_number(crop(canvas,total)) if layout else None,
                  raw_collected=white_number(crop(canvas,base)) if layout else None,
                  bright_board_slots=sum(x>380 for x in counts),hero_backs=hero_card_backs(canvas)))
Path('poker_ai_pro_reports/v41_dec08_visual_timeline.json').write_text(json.dumps(rows,indent=2),encoding='utf8')
