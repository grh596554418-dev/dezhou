"""Compare deterministic offline queries against the frozen v62 checkout."""
import sys,time,hashlib,json
from pathlib import Path
from collections import Counter
from statistics import median
sys.path.insert(0,str(Path(sys.argv[1]).resolve()))
from accept62 import challenge
from poker_ai_pro.retrieval58 import retrieve
from poker_ai_pro import retrieval58
assert __debug__ and Path(retrieval58.__file__).resolve().parents[1]==Path(sys.argv[1]).resolve()
def digest(q):
    return hashlib.sha256(json.dumps(q,sort_keys=True,allow_nan=False).encode()).hexdigest()
def run():
    jobs=list(challenge())
    for i in (0,9):
        retrieve(jobs[i][1],samples=16,generalize=True)
    out=[]
    for name,r,ev in jobs:
        before=digest(r)
        start=time.perf_counter()
        cpu=time.process_time()
        q=retrieve(r,samples=1024,seed=87239,generalize=True)
        cpu=time.process_time()-cpu
        elapsed=time.perf_counter()-start
        assert before==digest(r) and q['recommendation'] is None
        g=q['generalization']
        out.append(dict(name=name,status=g['status'],digest=digest(q),cpu=cpu,elapsed=elapsed))
    print(Counter(x['status'] for x in out),sum(x['elapsed'] for x in out),sum(x['cpu'] for x in out))
    Path(sys.argv[2]).write_text(json.dumps(out,indent=2))
if __name__=='__main__':run()
