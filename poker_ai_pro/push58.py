"""L1 for the v52 sampled matrix only. Depth excludes ante, includes blinds."""
import json
from hashlib import sha256
from pathlib import Path

BASE=Path(__file__).resolve().parent
CAL=BASE/'pf_cal52.json'
LP=BASE.parent/'poker_ai_pro_reports/lp52.json'
CAL_SHA='f5df3274f79af242f34e786f0588d4359fd067c0e8df8dd9166e3367a9ffa429'
LP_SHA='10c8b623b95a3a37675b3b0bfe272345258397dc83fda4cf980907bc0e449e72'


def _load(path, expected):
    data=path.read_bytes()
    if sha256(data).hexdigest()!=expected:
        raise ValueError('v52 matrix or LP certificate mismatch')
    return json.loads(data)


def cases():
    for depth in (20,40,60,100,150,200,300,400):
        for actor in ('SB','BB'):
            yield dict(street='preflop', game='chips', dealt=2,active=2,actor=actor,
                       sb=.5,bb=1,ante=.5,unit='BB',depth_after_ante_bb=depth,
                       rate=0,cap=0,tree='SB_jam_fold/BB_call_fold',
                       route='unopened' if actor=='SB' else 'SB_jam',
                       ranges='all_169_card_removal_v52',matrix='pf_cal52'), 'L1'


def lookup(problem):
    try:
        if type(problem) is not dict:
            raise ValueError('expected explicit matrix context')
        q=problem.copy()
        hand=q.pop('hero_class',None)
        key=json.dumps(q,sort_keys=True,allow_nan=False)
        if not any(json.dumps(c,sort_keys=True)==key for c,_ in cases()):
            raise ValueError('outside v52 sampled push/fold matrix')
        d=_load(CAL,CAL_SHA)
        depth=str(q['depth_after_ante_bb'])
        lp=_load(LP,LP_SHA)[depth]
        if not (lp['lower_bb']<=lp['lp_bb']<=lp['upper_bb'] and 0<=lp['gap_bb']<.001):
            raise ValueError('unverified matrix residual')
        move='jam' if q['actor']=='SB' else 'call'
        policy=dict(zip(d['classes'],d['strategies'][depth][move],strict=True))
        if 'hero_class' in problem:
            if hand not in policy:
                raise ValueError('invalid hand class')
            policy={hand:policy[hand]}
        return dict(level='L1',reason='exact v52 sampled matrix',policy=policy,
                    node_id=sha256((CAL_SHA+key).encode()).hexdigest(),
                    action=move,alternative='fold',certificate=lp,
                    matrix_sha256=d['matrix_sha256'],
                    scope='SB game value in BB over folding. LP gap excludes board sampling and tree bias.')
    except (TypeError,ValueError,OSError,RecursionError) as exc:
        return dict(level='miss',reason=str(exc),policy=None)
