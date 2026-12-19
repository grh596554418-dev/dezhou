from pathlib import Path
import json,gzip,hashlib
import cv2
from PIL import Image,ImageDraw

reports=Path('poker_ai_pro_reports')
source=Path('live_recordings/20261211_002515_c52b363a/video.mp4')
with gzip.open(reports/'v36_latest_visual_cache.jsonl.gz','rt',encoding='utf8') as f:
    header=json.loads(next(f))
    observations=list(map(json.loads,f))
assert header['source_sha256']==hashlib.sha256(source.read_bytes()).hexdigest()
def value(row,key):
    field=row['fields'].get(key,{})
    return field.get('value') if field.get('confidence',0)>=.78 else None
def readings(i):
    r=observations[i]
    return dict(frame=i,dealer=value(r,'dealer'),surface=value(r,'surface'),
                board=[value(r,f'board.{s}') for s in range(1,6)],
                hero=[value(r,f'hero.{s}') for s in (1,2)],
                pot=value(r,'pot.total'),collected=value(r,'pot.collected'),
                wagers=[value(r,f'seat.{s}.bet') for s in range(1,10)])
timeline=list(map(readings,range(len(observations))))
posts=[]
changed=[]
for r in timeline:
    if not r['dealer'] or r['surface']!='table' or r['board']!=[False]*5:continue
    if (type(r['collected']) is int and r['collected'] in range(6,28,3)
            and all(type(x) is int for x in r['wagers'])
            and sorted(x for x in r['wagers'] if x)==[3,6] and r['pot']==r['collected']+9):
        if posts and posts[-1]['dealer']==r['dealer'] and r['frame']-posts[-1]['last']<=12:
            posts[-1]['last']=r['frame']
        else:posts.append(dict(first=r['frame'],last=r['frame'],dealer=r['dealer'],evidence=r))
    if r['frame']>0:
        prior=[k for k in timeline[max(0,r['frame']-5):r['frame']] if k['dealer']]
        if prior and prior[-1]['dealer']!=r['dealer']:changed.append(r)
captures=posts[:-1]
assert posts[-1]['first']==4967 and len(captures)==61
cases=sorted(captures+[dict(first=45,last=46,dealer=8,evidence=timeline[45])],key=lambda x:x['first'])
v=cv2.VideoCapture(str(source))
for start in range(0,len(cases),10):
    selection=cases[start:start+10]
    output=Image.new('RGB',(len(selection)*112,3*220),'white')
    draw=ImageDraw.Draw(output)
    for i,label in enumerate(selection):
        center=label['first']
        label['review_image']=f'v39_timeline_{start//10}.jpg'
        label['review_frames']=[max(0,center+j) for j in (-3,0,3)]
        for q,n in enumerate(label['review_frames']):
            v.set(1,n);ok,bgr=v.read();assert ok
            x,y=i*112,q*220
            output.paste(Image.fromarray(cv2.resize(bgr,(112,199))[:,:,::-1]),(x,y))
            draw.text((x,y+200),str(n),fill='black')
    output.save(reports/f'v39_timeline_{start//10}.jpg')
index=dict(source_sha256=header['source_sha256'],frames=len(timeline),candidates=cases,
           retained_dealer_changes=changed,unresolved=[dict(first=4965,last=4968,
                evidence='Vacated seats after settlement, transient forced-post OCR, no new dealt cards independently visible')])
(reports/'v39_boundary_candidates.json').write_text(json.dumps(index,indent=2),encoding='utf8')
