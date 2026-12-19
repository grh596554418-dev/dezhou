"""Cross-check each training context with an uncached scan on both streets."""
from accept67 import CUTOFF,GAME,HandProfileSnapshot
from accept75 import history_sha
from pathlib import Path
from poker_ai_pro.history import calibration77 as model,postscan67,raise_responses
from collections import Counter
from contextlib import closing
import sys,json


def check(db):
    sha=history_sha(db)
    p=HandProfileSnapshot().pin(db,'index80',CUTOFF)
    with closing(p.db):
        rows=[r for r in raise_responses.scan(db,GAME,CUTOFF,'',connection=p.db,exclude_hero=True) if model.training_allowed(r)]
        rows+=list(postscan67.scan(db,GAME,CUTOFF,'',connection=p.db))
    totals=Counter()
    for street in ('preflop','flop','turn','river'):
        samples=[r for r in rows if r.get('street','preflop')==street]
        idx=model.prepare(samples,street)
        for r in samples:
            for pid in (r['player_id'],None):
                k=dict(street=street,kind=r['raise_number'],active=r['active'],position=r['position'],
                       prior=r['prior_call'],size=r['size'],depth=r['depth'],player=pid)
                assert model.fit(samples,**k)==model.fit(idx,**k)
                totals[street]+=1
    assert sha==history_sha(db) and sum(totals.values())==1894
    return dict(history=sha,as_of=CUTOFF,checks=totals)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    result=check(Path(sys.argv[1])/'poker_ai_pro_history.sqlite')
    print(result)
    Path(sys.argv[2]).write_text(json.dumps(result,indent=1),encoding='utf8')
