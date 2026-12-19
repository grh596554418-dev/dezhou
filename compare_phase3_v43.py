from pathlib import Path
from collections import Counter
import json,cv2
from PIL import Image,ImageDraw

root=Path('poker_ai_pro_reports')
out=root/'phase3_v43_two_recordings'
out.mkdir(exist_ok=True)
def read_lines(path):
    with path.open(encoding='utf8') as stream:return list(map(json.loads,stream))
def by_frame(p):
    indexed={}
    for r in read_lines(p/'panel.p2g54.jsonl'):
        snap=r.get('input_snapshot') or {}
        frame=(snap.get('replay') or {}).get('frame')
        if frame is not None:indexed[frame]=r
    return indexed
def details(p):
    return json.loads((p/'summary.json').read_bytes())
def starts(p):
    return [(r['frame'],r['dealer'],r['start_kind']) for r in read_lines(p/'frames.jsonl') if r.get('start_kind')]
result={}
for code,session,n,starts_count in [('A','20261208_012240_577d5758',2160,24),('B','20261211_002515_c52b363a',4984,62)]:
    prior=root/f'{session}_full_v42_publish'
    current=root/f'{session}_full_v43_release'
    old,new=map(details,(prior,current))
    assert old['frames']==new['frames']==n
    assert starts(prior)==starts(current) and len(starts(current))==starts_count
    before,after=map(by_frame,(prior,current))
    video=cv2.VideoCapture(f'live_recordings/{session}/video.mp4')
    comparisons=[]
    for w in old['details']:
        matches=[v for v in new['details'] if w['street']==v['street']
                 and w['start']<=v['end'] and v['start']<=w['end']]
        ev=next((v['ev'] for v in matches if v['ev'] is not None),None)
        first=ev if ev is not None else next((v['reason_frame'] for v in matches if v['reason_frame'] is not None),w['start'])
        r0=before.get(w['ev'] if w['ev'] is not None else w['reason_frame'],{})
        r1=after.get(first,{})
        def evidence(r):return r.get('input_snapshot') or {}
        item=dict(before_window=w,after_windows=matches,ev_frame=ev,original_first_blocker=r0.get('failure_reason'),
                  new_first_blocker=r1.get('failure_reason'),before=evidence(r0),after=evidence(r1))
        if ev is not None and w['ev'] is None:
            route=evidence(r1)['replay']['panel_route']
            relevant=[a for a in route if any(key in (a['evidence'] or '') for key in
                      ('street_change','ordered_call_raise_stack_and_pot'))]
            anchors={ev}
            for action in relevant:
                anchors.update(int(x) for x in action['evidence'].split(':',2)[:2])
            anchors=sorted(anchors)
            img=Image.new('RGB',(145*len(anchors),280),'white');draw=ImageDraw.Draw(img)
            for i,frame in enumerate(anchors):
                video.set(1,frame);ok,pixels=video.read();assert ok
                img.paste(Image.fromarray(cv2.resize(pixels,(142,253))[:,:,::-1]),(145*i,0))
                draw.text((145*i,256),f'{code} frame {frame}',fill='black')
            name=f'{code}_{ev}_source.jpg';img.save(out/name,quality=90)
            item.update(relevant_actions=relevant,source_frames=anchors,source_sheet=name)
        comparisons.append(item)
    video.release()
    count=sum(x['before_window']['ev'] is not None and x['ev_frame'] is not None for x in comparisons)
    assert count==old['ev_windows'],(code,count,old['ev_windows'])
    result[code]=dict(frames=n,openings=starts_count,prior_ev=old['ev_windows'],preserved=count,
                      decision_windows=new['windows'],ev_windows=new['ev_windows'],blocked=new['windows']-new['ev_windows'],
                      official_suggestions=new['formal_suggestions'],remaining=new['blocked'],comparisons=comparisons)
(out/'phase3_window_comparison.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
for code,r in result.items():
    print(code,{k:v for k,v in r.items() if k not in ("remaining","comparisons")})
    print('new',[i['ev_frame'] for i in r['comparisons'] if i['ev_frame'] is not None and i['before_window']['ev'] is None])
