"""Frame-by-frame exposure test. No use of next frames to infer a decision."""
from accept101 import *
from windows75 import iter_corrected,verify

def measure(job):
    v,stamps,entries,target=job
    start=entries[0][0]
    obs=read((v,start,stamps))
    results=[]
    for i,r in entries:
        o=obs[i-start]
        s,seats,p,proof=attach(r,o)
        if proof:
            assert proof["value"]==target
        results.append(dict(frame=i,proved=bool(proof)))
    return results

if __name__=='__main__':
    root=Path(sys.argv[1])
    a=json.loads(Path('poker_ai_pro_reports/windows100.json').read_bytes())
    v={k:paths(root,k) for k in ('a','b')}
    records={(k,i):r for k,i,r in iter_corrected(root)}
    tasks=[];keys=[]
    for row in a['runs']:
        if row['level']!='blocked':continue
        k=row['session']
        i=row['last_frame']
        x=records[k,i]['input_snapshot']
        if len(x['replay']['legal_rule_profile']['clockwise_dealt_seats'])!=9:continue
        video,meta,_=v[k]
        entries=[(f,records[k,f]) for f in row['frames']]
        for f,r in entries:verify(r['input_snapshot'])
        left=x['state']['squid_remaining']
        target=('absent','present')[8-left-x['state']['squid_owners'].count('present')]
        tasks.append((str(video),[m['capture_ns'] for m in meta[row['first_frame']:i+1]],entries,target))
        keys.append(k+str(row['first_frame']))
    assert __debug__ and len(tasks)==17
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows=dict(zip(keys,pool.map(measure,tasks),strict=True))
    print(Counter(t['proved'] for r in rows.values() for t in r))
    Path(sys.argv[2]).write_text(json.dumps(rows,indent=1),encoding='utf8')
