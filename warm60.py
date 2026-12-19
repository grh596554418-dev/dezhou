from windows60 import window
from replay60 import *
if __name__=='__main__':
    root=Path(sys.argv[1])
    base=json.loads(Path('poker_ai_pro_reports/windows60.json').read_bytes())
    jobs=[]
    for label,items in base.items():
        v,m,logs=paths(root,label)
        for k,x in items.items():
            i=int(k)
            if x['status']!='awaiting_confirmation':continue
            start=max(0,next(q['frame'] for q in m if q['hand']==m[i]['hand'])-3)
            jobs.append((label,(str(v),start,[q['capture_ns'] for q in m[start:i+1]],[i])))
    summary={l:{} for l in 'ab'}
    with ProcessPoolExecutor(max_workers=9) as pool:
        for j,(l,r) in enumerate(zip([x[0] for x in jobs],pool.map(window,[x[1] for x in jobs]))):
            for i,item in r.items():
                item['expected']=base[l][str(i)]['expected']
                summary[l][i]=item
            if j%10==0:print(j,flush=True)
    for l,r in summary.items():print(l,Counter((i['status'],i['expected']==i['adopted']) for i in r.values()))
    Path('poker_ai_pro_reports/warm60.json').write_text(json.dumps(summary,indent=2))
