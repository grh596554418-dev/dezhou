from accept62 import challenge
from poker_ai_pro.retrieval58 import retrieve
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import json
def check(job):
    name,r,_=job
    out=retrieve(r,generalize=True,samples=32768,seed=61493)
    assert out['level']=='L3' and not out['recommendation']
    g=out['generalization']
    print(name,g['status'],g.get('weighted_error'),flush=True)
    return name,g
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows=dict(pool.map(check,list(challenge())[8:12]))
    Path('poker_ai_pro_reports/budget62.json').write_text(json.dumps(rows,indent=2,allow_nan=False),encoding='utf8')
