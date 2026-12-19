"""Smoke checks on the original v47 logs, not quality measurements."""
from pathlib import Path
import json,sys
from poker_ai_pro.pf_refine52 import analyze
from collections import Counter
out={}
for label in 'ab':
    path,=Path(sys.argv[1]).glob('*v47_final_'+label+'/panel.p2g54.jsonl')
    counts=Counter()
    issues=[]
    for r in map(json.loads,path.read_bytes().splitlines()):
        if r['ledger_status']!='READY' or r['input_snapshot']['state']['street']!='preflop':continue
        a=analyze(r,budget=8,iterations=3)
        counts[a['status']]+=1
        if a['status']=='unknown':
            issues.append([r['input_snapshot']['replay']['frame'],a['reason']])
        else:
            for t in a['actions']:
                assert any(m['action_type']==t['action'] and m['min_amount']<=t['target']<=m['max_amount'] for m in r['legal_actions'])
            assert abs(sum(t['policy'] for t in a['actions'])-1)<1e-7
    out[label]=dict(counts=counts,issues=issues)
print(out)
Path(sys.argv[2]).write_text(json.dumps(out,indent=2),encoding='utf8')
