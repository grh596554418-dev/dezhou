"""Model with and without response layers. Same range, history, cards and decisions."""
from pathlib import Path
import json,sys
from unittest.mock import patch
from contextlib import closing
from accept67 import HandProfileSnapshot,CUTOFF,example
from accept75 import history_sha
from poker_ai_pro.base73 import run,digest
from poker_ai_pro.history import calibration77 as model


def trial(db,view,known):
    r=example(9,'preflop')
    if known:
        r['input_snapshot']['replay']['reviewed_player_ids']={'5':5}
    key=digest(r)
    original=model.mixes
    def evaluate(mode):
        def filt(*a,**kw):
            g,p,d=original(*a,**kw)
            blank=(0.,)*4
            return (g if mode>=1 else blank),(p if mode>=2 else blank),d
        with patch.object(model,'mixes',filt):
            return run(r,history_db=db,profile_snapshot=view,refine=False,samples=1200,seed=21)
    qs=[evaluate(i) for i in range(3)]
    assert digest(r)==key and len({digest(q['ranges']) for q in qs})==1
    assert len({digest(q['baseline']['actions']) for q in qs})==1
    rows=[[[a['action'],a['target'],a['total_ev'],a['policy_weight']] for a in q['actions']] for q in qs]
    evidence=qs[-1]['baseline']['calibration77']
    assert evidence['group_uses'] and rows[0]!=rows[1]
    assert known==bool(evidence['personal_uses']) and known==(rows[1]!=rows[2])
    assert not any(q['baseline']['calibration77']['generic_uses']<0 for q in qs)
    return dict(input_digest=key,rows=rows,summary=evidence,personal=[
        a for a in qs[-1]['history_responses'].values() if a['personal_weight']])


if __name__=='__main__':
    if not __debug__: raise RuntimeError('Assertions required')
    db=Path(sys.argv[1])/'poker_ai_pro_history.sqlite'
    before=history_sha(db)
    v=HandProfileSnapshot().pin(db,'paired77',CUTOFF)
    with closing(v.db):
        result=dict(db=before,scope='Synthetic input, historical responses. Rows in order of prior, group, group plus validated individual. Same 1200 samples seed 21. No profitability claim.',
                    known=trial(db,v,True),anonymous=trial(db,v,False))
    assert history_sha(db)==before
    print(result['known']['summary'])
    Path(sys.argv[2]).write_text(json.dumps(result,allow_nan=False,indent=1),encoding='utf8')
