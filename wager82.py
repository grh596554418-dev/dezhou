"""Compare real visible wagers against reviewed routes. Require a fresh valid state."""
from dataclasses import replace
from copy import deepcopy
from pathlib import Path
import json,sys
from replay60 import paths,read,StateTracker
from accept75 import inputs
from poker_ai_pro.offline_review.panel import Review,panel_payload
from poker_ai_pro.offline_review.desktop82 import opponent_wager


def run(root):
    rec=inputs(root)[0]
    v,m,_=paths(root,'b')
    rows=[]
    for i,label,amount in [(16,'加注到',54),(1429,'下注',309),(3058,'下注',120)]:
        obs=read((str(v),i,[m[i]['capture_ns']]))[0]
        st=StateTracker(require_table_id=False).apply(obs)
        r=rec[f'b{i}_21']
        s=r['input_snapshot']['state']
        assert not opponent_wager(panel_payload(obs,st,Review("live_capture")),None,r)
        # Supply only the reviewed hand/street and valid-state marker. The visible
        # table values still come from this image and must agree with the ledger.
        valid=replace(st,hand_id=s['hand_id'],street=s['street'],status='ok')
        p=panel_payload(obs,valid,Review("live_capture"))
        text=opponent_wager(p,None,r)
        assert f'{label} {amount}' in text,(i,text)
        bad=deepcopy(r)
        bad['input_snapshot']['state']['contributions']=[0]*9
        assert not opponent_wager(p,None,bad)
        p['status']['frame']='stale'
        assert not opponent_wager(p,None,r)
        rows.append([i,text])
    return rows


if __name__=='__main__':
    if not __debug__: raise RuntimeError('Assertions required')
    out=run(Path(sys.argv[1]))
    print(out)
    Path(sys.argv[2]).write_text(json.dumps(out,indent=1,ensure_ascii=False),encoding='utf8')
