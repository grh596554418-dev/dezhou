from replay60 import *
from poker_ai_pro.vision import h5_squid_readings,compact_turn
from poker_ai_pro.h5_831 import table_geometry
from poker_ai_pro.hero60 import HeroEvidence,mark
from poker_ai_pro.observation import Observation
from poker_ai_pro.calibration import Calibration
def focus(job):
 label,root=job
 cv2.setNumThreads(1)
 v,meta,logs=paths(root,label)
 cap=cv2.VideoCapture(str(v))
 cal=Calibration.from_size(H5_831,*H5_ENCODED_SIZE,(0,0,*H5_ENCODED_SIZE))
 def make(value,confidence,rect,reason):return Field(value,confidence,cal.roi(rect),reason)
 history=HeroEvidence()
 rows=[]; stats=Counter()
 for i,m in enumerate(meta):
  ok,a=cap.read()
  assert ok and i==m['frame']
  z=cv2.resize(a,(556,984),interpolation=cv2.INTER_AREA)
  g=table_geometry(z)
  fields={}
  if g:
   h5_squid_readings(z,make,fields,g)
   fields['hero.to_act']=Field(*compact_turn(z)[:2])
   mark(z,fields,g,make)
  obs=Observation('desktop:'+str(i),'desktop',m['capture_ns'],cal.id+':'+str(g),fields,'ok' if g and m['surface']=='table' else 'unknown')
  history.update(obs,None,m['hand'])
  stats['frames']+=1
  if i not in logs:continue
  old=logs[i]['input_snapshot']['state']
  n=len(logs[i]['input_snapshot']['replay']['stacks'])
  count=fields.get('squid.remaining',Field())
  ref=next(y for end,y in MARKS[label] if len(rows)<end)
  hero=fields.get('squid.seat.1',Field())
  holders=[hero.value,*old['squid_owners'][1:]]
  stats['decisions']+=1
  stats['blank' if count.value is None else 'right' if count.value==ref else 'wrong']+=1
  if n==9:
   stats['nine']+=1
   if None in holders:stats['unknown_hero']+=1
   elif 8-holders.count('present')==count.value:stats['consistent']+=1
   else:stats['conflict']+=1
  rows.append(dict(frame=i,expected=ref,actual=count.value,confidence=count.confidence,
      why=count.reason,roi=count.roi,seat1=hero.value,evidence=hero.reason,dealt=n,
      prior=old['squid_remaining'],observed=holders.count('present'),same_hand=m['hand']==old['hand_id']))
 assert not cap.read()[0] and len(rows)==len(logs)
 cap.release()
 print(label,stats,flush=True)
 return dict(label=label,sha256=meta[0]['source_sha256'],stats=stats,items=rows)
if __name__=='__main__':
 with ProcessPoolExecutor(max_workers=2) as pool:
  results=list(pool.map(focus,[(l,Path(sys.argv[1])) for l in 'ab']))
 Path('poker_ai_pro_reports/counters60.json').write_text(json.dumps(results,indent=2),encoding='utf8')
