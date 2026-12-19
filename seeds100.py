"""Paired out-of-seed audit using a frozen V95 cohort, with no player data export."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json,sys
if __name__=="__main__" or __name__=="__mp_main__":
    sys.path.insert(0,str(Path.cwd()))
from replay82 import groups,seed_job,history_sha,LIVE_PANEL_VERSION

def main(root,output):
    ref=json.loads(Path("poker_ai_pro_reports/windows95.json").read_bytes())
    old={r["input"]:r for r in ref["runs"] if r["level"]=="B"}
    jobs,_,_=groups(root)
    db=root/"poker_ai_pro_history.sqlite"
    before=history_sha(db)
    cases=[(m["session"],m["first_frame"],record,db,seed)
           for m,record,_ in jobs if m["input"] in old for seed in (79,313)]
    if len(cases)!=162 or not __debug__:raise RuntimeError("coverage")
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows=list(pool.map(seed_job,cases))
    assert all(r["input"] in old for r in rows) and history_sha(db)==before
    output.write_text(json.dumps(dict(version=LIVE_PANEL_VERSION,results=rows)),encoding="utf8")
    print("verified",len(rows))
if __name__=="__main__":main(Path(sys.argv[1]),Path(sys.argv[2]))
