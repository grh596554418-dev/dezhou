"""Regression evidence for v75. Does not read hand outcomes or write to history."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from itertools import combinations
import json
from pathlib import Path
from unittest.mock import patch

from accept67 import example
from accept75 import ROOT, HandProfileSnapshot, check, inputs, history_sha, ranked
from coverage73 import cases, small
from poker_ai_pro import base73, g54_offline_tree as tree, prebase73
from poker_ai_pro.g54.poker_math.cards import DECK
from poker_ai_pro.g54.poker_math.hand_masks import mask_rank
from poker_ai_pro.offline_review.ranges import strength
from tests.spots55 import _build


def run_pinned(record, db, **opts):
    rep = record['input_snapshot']['replay']
    view = HandProfileSnapshot().pin(db, rep['hand_id'], rep['timestamp'])
    with closing(view.db):
        q = base73.run(record, history_db=db, profile_snapshot=view, **opts)
    check(q)
    return q


def job(args):
    key, record, db, seed = args
    q = run_pinned(record, db, seed=seed)
    row = ranked(q)[1][0]
    return dict(key=key, seed=seed, first=[row['action'], row['target']], samples=q['samples'],
                payoff=q['baseline']['payoff'], overlap=q['paired71']['overlap'])


def independent_value(b):
    import numpy as np
    from scipy.optimize import linprog
    a = np.array(b['payoff'])
    m, n = a.shape
    solution = linprog([0]*m+[-1], A_ub=np.column_stack((-a.T, np.ones(n))),
                       b_ub=np.zeros(n), A_eq=[[1]*m+[0]], b_eq=[1],
                       bounds=[(0, 1)]*m + [(None, None)], method='highs')
    assert solution.success
    error = abs(-solution.fun - b['solution']['value'])
    assert error < 1e-7
    return error


def first(record):
    return [[a['action'], a['target']] for a in record['decision']['actions']][:1]


def seeds(records, refs, db, accepted):
    jobs = []
    stats = {}
    gaps = []
    for row in accepted['runs']:
        key, b = row['key'], row['baseline']
        assert b['input_sha256'] == refs[key]['baseline']['input_sha256']
        if b['level'] == 'blocked':
            continue
        gaps.append(independent_value(b))
        stats[key] = dict(v74=first(refs[key])[0], first=first(row)[0], other=[],
                          overlap=row['decision']['sampling_overlap'])
        for seed in [79, 313]:
            jobs.append((key, records[key], db, seed))
    assert len(gaps) == 18 and len(jobs) == 36
    with ProcessPoolExecutor(max_workers=3) as pool:
        for x in pool.map(job, jobs):
            stats[x.pop('key')]['other'].append(x)
    for item in stats.values():
        kind, target = item['first']
        actions = [x['first'] for x in item['other']]
        item['variation'] = ('action' if any(a != kind for a, _ in actions)
                             else 'size' if any(t != target for _, t in actions) else 'same')
    return dict(max_lp_error=max(gaps), variation=Counter(x['variation'] for x in stats.values()),
                changes_from_v74=sum(x['v74'] != x['first'] for x in stats.values()), runs=stats)


def capped(record, db):
    q = run_pinned(record, db, refine=False, samples=1200, seed=21)
    rows = {(r['action'], r['target']): (r, m)
            for r, m in zip(q['actions'], q['baseline']['payoff'], strict=True)}
    a, ma = rows['RAISE', 1246]
    b, mb = rows['ALL_IN', 2213]
    assert ma == mb and a['total_ev'] == b['total_ev']
    assert a['example'][1:] == b['example'][1:]
    excess = b['trace']['refund_chips'] - a['trace']['refund_chips']
    assert excess == (2213-1246)*q['samples']
    assert a['trace']['side_pot_paths'] == b['trace']['side_pot_paths'] > 0
    return dict(raise_to_1246=ma, all_in_2213=mb, excess_refunded_per_draw=excess/q['samples'],
                side_pot_paths=a['trace']['side_pot_paths'], samples=q['samples'])


def rivers(db):
    # At a universal chop, betting cannot outperform a check through folds.
    r = _build('public75', 2, 1, 'river', dict(preflop=[(1,18),(2,18)], flop=[(2,0),(1,0)],
               turn=[(2,0),(1,0)], river=[(2,0)]))
    r['input_snapshot']['state'].update(visible_cards='Ah Kh Qh Jh Th'.split(), hero_cards=['2d','3c'])
    q = base73.run(r, refine=False, samples=1200)
    check(q)
    results = [(x['action'], x['target'], x['total_ev']) for x in q['actions']]
    assert any(a == 'BET' and t == 42 for a, t, _ in results)
    assert all(v <= 1e-9 for _, _, v in results)
    assert q['all_in_branches']['all_fold']['count'] == 0

    # Supply a known private hand through the sampler only. Inspect the final fold
    # probability consumed by the scenario calculation after real history mixing.
    r = example(2, 'river')
    board = ('Th','Jh','Qh','7d','3c')
    hero, other = ('9s','9c'), ('Kh','Ah')
    r['input_snapshot']['state'].update(visible_cards=board, hero_cards=hero)
    combos = list(combinations([c for c in DECK if c not in board + hero], 2))
    index = combos.index(other)
    ranks = [mask_rank(board + pair) for pair in combinations(set(DECK)-set(board+other), 2)]
    assert len(ranks) == 990 and min(mask_rank(board+other) > x for x in ranks)
    with patch.object(tree, 'bisect_right', return_value=index), \
         patch.object(base73, 'adjust', wraps=base73.adjust) as used:
        q = run_pinned(r, db, refine=False, samples=80)
    folds = [args[1] for args, _ in used.call_args_list]
    assert folds and min(folds) == max(folds) == 0
    layers = [x for x in q['history_responses'].values() if x['chosen_group']]
    bet = next(x for x in q['actions'] if x['action']=='BET' and x['target']==28)
    assert layers and bet['example'][1][1] != 'FOLD'
    return dict(split_evs=results, winning_combos=len(ranks), responses=len(folds),
                max_fold=max(folds), history_layers=layers, example=bet['example'])


def prices():
    out = []
    for size in (30, 60, 240, 597):
        r = _build('prices75', 9, 6, 'preflop', dict(preflop=[(4,size),(5,size)]))
        q = base73.run(r, refine=False, samples=8)
        masses = Counter()
        hero = r['input_snapshot']['state']['hero_cards']
        for hand in combinations([c for c in DECK if c not in hero], 2):
            _, (_, call, _), _ = prebase73.prior(hand, position='UTG+1', due=size, call=size,
                minimum=min(597, 2*size-6) if size < 597 else None, active=9, callers=0,
                raises=1, facing=(size-6,36,4), total=36+size, stack=597, last=False,
                bb=6, all_in=size==597)
            masses[strength(hand, ())] += call
        expected = {k: v/sum(masses.values()) for k, v in masses.items()}
        actual = q['ranges'][5]['updated_mass']
        error = max(abs(actual[k]-v) for k,v in expected.items())
        assert error < 0.0002, (size, expected, actual)
        out.append(dict(size=size, opener=q['ranges'][4]['updated_mass'], caller=actual,
                        predicted=expected, max_error=error))
    assert out[0]['caller'] != out[1]['caller']
    return out


def stress(record, db):
    """Vary only responses to the initial B3058 shove, using effective prices."""
    from poker_ai_pro import postprior70
    hero = record['input_snapshot']['replay']['hero_seat']
    engine, prior = tree.betting_round, postprior70.prior
    out = []
    for factor in (1., 1.5, 2.):
        hits = 0
        in_shove = False

        def play(initial, wagers, move, choose, **kw):
            nonlocal in_shove
            in_shove = move == ('ALL_IN', 1940)
            try:
                return engine(initial, wagers, move, choose, **kw)
            finally:
                in_shove = False

        def changed(board, hand, **kw):
            nonlocal hits
            (fold, call, raise_p), target = prior(board, hand, **kw)
            if in_shove and kw['facing'] and kw['facing'][2] == hero:
                hits += 1
                if factor != 1.:
                    z = fold + factor*(call+raise_p)
                    return (fold/z, factor*call/z, factor*raise_p/z), target
            return (fold, call, raise_p), target

        with patch.object(tree, 'betting_round', play), patch.object(postprior70, 'prior', changed):
            q = run_pinned(record, db, refine=False, samples=1200)
        assert hits
        lead = ranked(q)[1][0]
        out.append(dict(factor=factor, changed_branch_responses=hits, first=[lead['action'], lead['target']],
                        all_fold=q['all_in_branches']['all_fold']['count'],
                        ev=[[x['action'],x['target'],x['total_ev']] for x in q['actions']]))
    assert all(x['ev'][:-1] == out[0]['ev'][:-1] and x['ev'][-1][:2] == ['ALL_IN', 1940] for x in out)
    return out


def coverage():
    results = Counter()
    for bb in (4, 6):
        for key, r in cases():
            if bb == 4:
                small(r)
            before = base73.digest(r)
            q = base73.run(r, refine=False, samples=32)
            check(q)
            assert q['baseline']['level'] == 'B' and before == base73.digest(r)
            results[str(bb)] += 1
    assert sum(results.values()) == 128
    return results


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('--out', type=Path, default=ROOT/'quality75.json')
    args = parser.parse_args()
    db = args.root.resolve()/'poker_ai_pro_history.sqlite'
    history_sha(db)
    records, refs = inputs(args.root.resolve())
    accepted = json.loads((ROOT/'accept75.json').read_bytes())
    report = dict(capped=capped(records['b1429_21'],db), rivers=rivers(db), prices=prices())
    print('Counterexamples', report, flush=True)
    report['stress'] = stress(records['b3058_21'], db)
    report['coverage'] = coverage()
    print('Coverage', report['coverage'], flush=True)
    report['seeds'] = seeds(records, refs, db, accepted)
    print('LP error and variation', report['seeds']['max_lp_error'], report['seeds']['variation'])
    history_sha(db)
    args.out.write_text(json.dumps(report, allow_nan=False, ensure_ascii=False, indent=1), encoding='utf8')
