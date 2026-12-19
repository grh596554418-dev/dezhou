"""Observe pre-ledger evidence on short original video segments. Not an end-to-end decision test."""
from replay60 import paths,read,StateTracker,Path,json,Counter,ProcessPoolExecutor
from poker_ai_pro.squid86 import SquidEvidence
import sys

def measure(job):
    a,r,v,stamps,hand=job
    f=r["last_frame"]
    obs=read((v,f-len(stamps)+1,stamps))
    tracker=StateTracker(require_table_id=False,game="classic-squid",ante=3)
    for o in obs:st=tracker.apply(o)
    proof=tracker.squid_evidence86 or {}
    raw=SquidEvidence().update(o,None,hand,ante=3)
    return dict(session=a,frame=f,start=f-len(stamps)+1,opening=raw["reason"],status=st.status,
                hero=(st.squid_owners or [None])[0],reason=proof.get("reason"))
if __name__=="__main__":
    data=json.loads(Path('poker_ai_pro_reports/windows100.json').read_bytes())
    tasks=[]
    for a in ['a','b']:
        v,meta,_=paths(Path(sys.argv[1]),a)
        for r in data["runs"]:
            if r["session"]!=a or r["level"]!='blocked':continue
            f=r["last_frame"]
            tasks.append((a,r,str(v),[m['capture_ns'] for m in meta[max(0,r['first_frame']-10):f+1]],meta[f]['hand']))
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows=list(pool.map(measure,tasks))
    print(Counter((r['status'],r['reason']) for r in rows))
    Path(sys.argv[2]).write_text(json.dumps(rows,indent=1),encoding='utf8')
