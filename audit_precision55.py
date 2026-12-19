"""Independent second samples. One prespecified preflop size across every table size."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
from tests.spots55 import table
from poker_ai_pro.multi55 import refine

def check(n):
    a=refine(table(n,'preflop'),('RAISE',60),budget=180000)
    t=a['actions'][0]
    return n,dict(**a['refinement'],n=a['samples'],chip_ev=t['chip_ev'],
                  multiple_call_rate=t['multiple_call_rate'],reraise_rate=t['reraise_rate'])

if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=5) as pool:
        data=dict(pool.map(check,range(2,10)))
    print([(k,d['n'],round(d['final_se'],4)) for k,d in data.items()])
    Path('poker_ai_pro_reports/precision55.json').write_text(json.dumps(data,indent=2),encoding='utf8')
