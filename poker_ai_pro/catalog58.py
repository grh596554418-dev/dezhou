"""Read-only restricted two-seat river subgame. Policies belong to OOP only."""
from hashlib import sha256
from itertools import permutations
from pathlib import Path
import json

ASSET = Path(__file__).resolve().parents[1]/'poker_ai_pro_reports/catalog58.json'
EXPECTED = 'fc3d09c4057ff28b782ea95c058930bac6ded4551cb4148a13f321b64be85674'
RAKE = 'continuous_all_including_split'
SUITS = 'cdhs'


def _read():
    data = ASSET.read_bytes()
    if sha256(data).hexdigest() != EXPECTED:
        raise ValueError('river catalog digest mismatch')
    return json.loads(data)


def _key(q):
    return sha256(json.dumps(q, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _cards(cards, n):
    if (type(cards) not in (list, tuple) or len(cards) != n or
            any(type(c) is not str or len(c)!=2 or c[0] not in '23456789TJQKA'
                or c[1] not in SUITS for c in cards) or len(set(cards)) != n):
        raise ValueError('invalid cards')


def _canon(board):
    _cards(board,5)
    def change(perm):
        mapped=[c[0]+perm[SUITS.index(c[1])] for c in board]
        return sorted(mapped[:3])+mapped[3:],perm
    b,p=min(change(p) for p in permutations(SUITS))
    return b,dict(zip(p,SUITS))


def cases():
    data=_read()
    for n in data['nodes'].values():
        yield dict(n['context'], rake_model=RAKE),'L1'
    for t in data['targets'].values():
        yield dict(data['nodes'][t['source']]['context'],bet=t['bet'],rake_model=RAKE),'L2'


def lookup(context):
    try:
        if type(context) is not dict or context.get('rake_model')!=RAKE:
            raise ValueError('explicit continuous rake including split pots required')
        q=context.copy()
        del q['rake_model']
        board=q.get('board')
        q['board'],inverse=_canon(board)
        if 'hero_cards' in q:
            _cards(q['hero_cards'],2)
            if set(q['hero_cards']).intersection(board):
                raise ValueError('private card collision')
        hero=q.pop('hero_cards',None)
        data=_read()
        key=_key(q)
        t=data['targets'].get(key)
        source=t['source'] if t else key
        n=data['nodes'].get(source)
        if not n:
            raise ValueError('unverified river game or size')
        policy={}
        for h,p in n['bet'].items():
            pair=(h[0]+inverse[h[1]],h[2]+inverse[h[3]])
            if hero is None or set(pair)==set(hero):
                policy[''.join(pair)]=p
        if not policy:
            raise ValueError('outside canonical OOP range')
        return dict(level='L2' if t else 'L1', reason='validated size transfer' if t else 'exact restricted river game',
                    policy=policy, source_bet=n['context']['bet'],target_bet=q['bet'],
                    loss_chips=t['loss'] if t else None,source_gap_chips=n['gap'],
                    direct_gap_chips=t['direct_gap'] if t else None,node_id=source,target_id=key,
                    scope='OOP bet frequencies, else check. Range-level errors only. Restricted river, no raises.')
    except (TypeError, ValueError, OSError, RecursionError) as exc:
        return dict(level='miss',reason=str(exc),policy=None)
