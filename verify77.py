"""Acceptance checks using frozen history, held-out sources and two video frames per session."""
from pathlib import Path
from collections import Counter
from contextlib import closing
import json, sys
from unittest.mock import patch
from forecast67 import score, rm, split
from accept67 import HandProfileSnapshot,CUTOFF,GAME,examples
from poker_ai_pro.history import postscan67, raise_responses as pre, calibration77 as model
from poker_ai_pro.history import postmix67
from accept75 import history_sha, iter_corrected
from replay60 import paths, read


def frames(root):
    out=[]
    lookup={(l,i):r['input_snapshot']['state'] for l,i,r in iter_corrected(root)}
    for label, points in [('a',(312,1194)),('b',(1429,3058))]:
        video, meta, _=paths(root,label)
        for i in points:
            obs=read((str(video), i, [meta[i]['capture_ns']]))[0]
            e=lookup[label,i]['squid_remaining']
            x=obs.fields['squid.remaining'].value
            assert e is not None and x==e
            out.append([label,i,obs.status,e,x])
    return out


def audit(rows):
    # Apply the same reserve exclusions across both comparison arms.
    rows=[r for r in rows if rm.training_allowed(r) and r['source_archive_sha256'] not in rm.HELD_OUT_SOURCES]
    checks=Counter()
    ids=set()
    for r in rows:
        k=dict(street=r['street'],kind=r['raise_number'],active=r['active'],position=r['position'],
               prior=r['prior_call'],size=r['size'],depth=r['depth'],player=r['player_id'])
        g,p,d=model.fit(rows,**k)
        assert (not g[0] or d['group_hands']>=12) and (not p[0] or d['personal_hands']>=12)
        assert abs(d['net_group_weight']+d['personal_weight']+d['prior_weight']-1)<1e-8
        if p[0]:
            val=d['personal_validation']
            assert val['personal_brier']<val['peer_brier']
            ids.add(r['player_id'])
        if r['depth'] is None:
            assert 'exact_depth' not in (d['chosen_group'],d['chosen_personal'])
        checks[d['personal_reason']]+=1
    with patch.object(postmix67,'mixes',model.fit):
        held=score(rows)
    return dict(opportunities=len(rows),unique_hands=len({r['hand_id'] for r in rows}),
                unknown_depth=sum(r['depth'] is None for r in rows),eligible_persons=len(ids),
                context_checks=checks,leave_source_out=held)


def run(root):
    db=root/'poker_ai_pro_history.sqlite'
    before=history_sha(db)
    view=HandProfileSnapshot().pin(db,'verify77',CUTOFF)
    with closing(view.db):
        before_flop=[dict(r,street='preflop') for r in pre.scan(db,GAME,CUTOFF,'',connection=view.db,exclude_hero=True)]
        after=list(postscan67.scan(db,GAME,CUTOFF,'',connection=view.db))
    out=dict(history=before,as_of=CUTOFF,game=GAME,pre=audit(before_flop),post=audit(after),
        scope='Context checks measure evidence coverage, not accuracy. Hold out one connected source at a time using forecast67.py proxy prior, not chronological or conditional on cards. Roles and actions within hands are dependent. Decoded field only checks squid remaining.',
        frames=frames(root))
    assert history_sha(db)==before
    return out


if __name__=='__main__':
    if not __debug__: raise RuntimeError('Assertions required')
    report=run(Path(sys.argv[1]))
    for part in [report['pre'],report['post']]:
        print(part['opportunities'],part['eligible_persons'],part['context_checks'],part['leave_source_out'].get('overall'))
    print(report['frames'])
    Path(sys.argv[2]).write_text(json.dumps(report,indent=1,allow_nan=False),encoding='utf8')
