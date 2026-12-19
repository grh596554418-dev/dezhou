from replay60 import *
def window(job):
    video,start,stamps,targets=job
    out={}
    tracker=StateTracker(require_table_id=False)
    for i,o in enumerate(read((video,start,stamps)),start):
        st=tracker.apply(o)
        if i not in targets:continue
        x=o.fields.get('squid.remaining',Field())
        out[i]=dict(counter=x.value,adopted=st.squid_remaining,why=x.reason,seat1=o.fields.get('squid.seat.1',Field()).reason,status=st.status)
    return out
def audit(root):
    jobs=[]
    for label in 'ab':
        v,m,logs=paths(root,label)
        groups=[]
        for i in sorted(logs):
            if not groups or i>groups[-1][-1]+1:groups.append([])
            groups[-1].append(i)
        for g in groups:
            start=max(0,g[0]-3)
            jobs.append((label,(str(v),start,[x['capture_ns'] for x in m[start:g[-1]+1]],g)))
    summary={l:{} for l in 'ab'}
    with ProcessPoolExecutor(max_workers=8) as pool:
        for j,(label,part) in enumerate(zip([x[0] for x in jobs],pool.map(window,[x[1] for x in jobs]))):
            summary[label].update(part)
            if j%20==0:print(j,len(jobs),flush=True)
    for l,results in summary.items():
        assert len(results)==MARKS[l][-1][0]
        for j,t in enumerate(results.values()):
            t['expected']=next(n for k,n in MARKS[l] if k>j)
        print(l,Counter((r['counter']==r['expected'],r['adopted']==r['expected'],r['status']) for r in results.values()))
    Path('poker_ai_pro_reports/windows60.json').write_text(json.dumps(summary,indent=2))
if __name__=='__main__':audit(Path(sys.argv[1]))
