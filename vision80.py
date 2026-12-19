"""Decode real images. Compare to reviewed snapshots, measuring component latencies separately."""
from replay60 import paths,cv2,Image,ReplayVision,H5_831,H5_ENCODED_SIZE
from accept75 import inputs,iter_corrected
from windows75 import verify
from time import perf_counter_ns as clock
from statistics import median
from collections import Counter
from pathlib import Path
import math,sys,json


def values(obs,state):
    expected={'hero.to_act':True,'dealer':state['dealer'],'pot.total':state['pot'],
              'squid.remaining':state['squid_remaining']}
    for n,cards in [('hero',state['hero_cards']),('board',state['visible_cards'])]:
        for i,card in enumerate(cards,1):
            expected[n+'.'+str(i)]=card
    for seat,stack in enumerate(state['stacks'],1):
        if stack is not None and state['seats'][seat-1]:
            expected[f'seat.{seat}.stack']=stack
    return {k:[v,obs.fields[k].value if k in obs.fields else None] for k,v in expected.items()}


def stats(rows):
    result={}
    for k in ['decode_ms','vision_ms','ledger_verify_ms','previous_interval_ms']:
        vals=sorted(row[k] for row in rows)
        result[k]=[round(v,2) for v in (median(vals),vals[math.ceil(.95*len(vals))-1],max(vals))]
    fields={}
    for row in rows:
        for key,(exp,val) in row['fields'].items():
            group='stack' if key.startswith('seat.') else key.split('.')[0] if key.startswith(('hero.1','hero.2','board.')) else key
            c=fields.setdefault(group,Counter())
            if exp is not None:
                c['total']+=1
                c['missing' if val is None else 'match' if val==exp else 'different']+=1
    return dict(ms_median_p95_max=result,fields=fields)


def run(root,on_verified=None):
    cv2.setNumThreads(1)
    keys={k.split('_')[0] for k in inputs(root)[0]}
    records={(l,i):r for l,i,r in iter_corrected(root)}
    items=[]
    for l in 'ab':
        video,meta,_=paths(root,l)
        vis=ReplayVision(H5_831,None,None,(0,0,*H5_ENCODED_SIZE),read_table_id=False,nickname_ocr=False)
        v=cv2.VideoCapture(str(video))
        try:
            for (label,i),r in records.items():
                if label!=l or f'{label}{i}' not in keys:
                    continue
                assert v.set(1,i)
                t0=clock()
                ok,im=v.read()
                assert ok and int(v.get(1))==i+1
                with Image.fromarray(cv2.cvtColor(im,cv2.COLOR_BGR2RGB)) as frame:
                    t1=clock()
                    obs=vis.read(frame,'desktop:'+str(i),'desktop',meta[i]['capture_ns'])
                    t2=clock()
                x=r['input_snapshot']
                t3=clock()
                verify(x)
                t4=clock()
                items.append(dict(key=f'{label}{i}',status=obs.status,fields=values(obs,x['state']),
                   previous_interval_ms=(meta[i]['capture_ns']-meta[i-1]['capture_ns'])/1e6,
                   decode_ms=(t1-t0)/1e6,vision_ms=(t2-t1)/1e6,ledger_verify_ms=(t4-t3)/1e6))
                if on_verified:
                    assert all(x==y for x,y in items[-1]['fields'].values() if x is not None)
                    on_verified(r,items[-1],t0)
        finally:
            v.release()
    assert len(items)==len(keys)==24
    return dict(summary=stats(items),rows=items,scope='Decoded MP4 images versus corresponding corrected ledger snapshots. No independent manual ground truth, name OCR or live capture. Video seek excluded. Ledger validation uses archived history, not inference from an isolated frame. Previous interval describes recording cadence, not latency.')


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    report=run(Path(sys.argv[1]))
    print(report['summary'])
    Path(sys.argv[2]).write_text(json.dumps(report,indent=1),encoding='utf8')
