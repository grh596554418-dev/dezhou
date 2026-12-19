"""Additional offline replay. Group identical decision inputs and retest the final frame."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from accept75 import ROOT, history_sha, iter_corrected
from quality75 import run_pinned
from poker_ai_pro.base73 import digest
from poker_ai_pro.g54.p1_engine import bind_input
from poker_ai_pro.g54.p1_rules import derive_limits
from poker_ai_pro.g54.state import TableState
from poker_ai_pro.g54_conditioning import as_route
from poker_ai_pro.seat_rules import positions_by_seat
from poker_ai_pro.effective75 import initial_wagers
from poker_ai_pro.ranges75 import preflop_contexts
from poker_ai_pro.offline_review.unified69 import ranked
from replay60 import paths, read


def verify(x):
    state, rep = x['state'].copy(), x['replay']
    for k in ('visible_cards','hero_cards','seats','stacks','contributions','squid_owners'):
        if state.get(k) is not None:
            state[k] = tuple(state[k])
    b = bind_input(TableState(**state), rep)
    initial = derive_limits(b, continuation=True)
    route = as_route(rep['panel_route'], state['street'], rep['frame'])
    assert len(route) == len(rep['panel_route'])
    order = rep['legal_rule_profile']['clockwise_dealt_seats']
    positions = positions_by_seat(state['dealer'], order, ring=order, heads_up_button='SB')
    preflop_contexts(b, route, positions)
    wagers = initial_wagers(b.ledger, state['street'], initial)
    assert sum(wagers.values()) + sum(b.ledger.balances('ante').values()) == state['pot']


def one(job):
    label, frames, r, db = job
    before = digest(r)
    q = run_pinned(r, db)
    assert before == digest(r)
    b = q['baseline']
    rows = ranked(q)[1] if b['level'] == 'B' else []
    return dict(session=label, frames=frames, street=q['street'], n=q['samples'], level=b['level'],
                first=[rows[0]['action'], rows[0]['target']] if rows else None, input=b['input_sha256'],
                payoff_sha=digest(b.get('payoff')))


def run(root):
    groups = defaultdict(list)
    db = root / 'poker_ai_pro_history.sqlite'
    history_sha(db)
    blocked = []
    for label, frame, r in iter_corrected(root):
        x = r['input_snapshot']
        s, p = x['state'], x['replay']
        try:
            verify(x)
        except ValueError as e:
            assert (label, frame) == ('b', 4931) and 'pending actor' in str(e), (label, frame, e)
            blocked.append([label, frame, str(e)])
            continue
        keys = 'hand_id street hero_cards visible_cards pot contributions stacks dealer squid_remaining squid_owners'
        route = [(a['street'], a['seat'], a['kind'], a.get('amount')) for a in p['panel_route']]
        k = digest([label, *[s[y] for y in keys.split()], p['reviewed_player_ids'], route])
        groups[label, k].append((frame, r))
    assert len(blocked) == 1 and len(groups) == 110 and sum(map(len, groups.values())) == 407
    jobs = [(label, [i for i, _ in g], g[-1][1], db) for (label, _), g in groups.items()]
    with ProcessPoolExecutor(max_workers=4) as pool:
        runs = []
        for row in pool.map(one, jobs):
            runs.append(row)
            if len(runs) % 10 == 0:
                print(len(runs), Counter(r['level'] for r in runs), flush=True)
    # Decode two separate instants per recording. Check one input field; no
    # suggestion is derived from these isolated images without a full ledger.
    frames = []
    for label, points in [('a', (312,1194)), ('b', (1429,3058))]:
        video, meta, _ = paths(root, label)
        for i in points:
            obs = read((str(video), i, [meta[i]['capture_ns']]))[0]
            target = next(r for l, ids, r, _ in jobs if label == l and i in ids)
            expected = target['input_snapshot']['state']['squid_remaining']
            field = obs.fields.get('squid.remaining')
            frames.append(dict(session=label, frame=i, status=obs.status, expected=expected,
                               observed=field.value if field else None))
    history_sha(db)
    return dict(valid_frames=407, rejected=blocked, levels=Counter(r['level'] for r in runs),
                decoded=frames, runs=runs)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('--out', type=Path, default=ROOT/'windows75.json')
    args = parser.parse_args()
    data = run(args.root.resolve())
    print(data['levels'], data['decoded'])
    args.out.write_text(json.dumps(data, indent=1), encoding='utf8')
