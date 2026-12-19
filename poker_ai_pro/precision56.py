"""Offline two-stage estimates. Only the independent main draws enter action EVs."""
from math import ceil, hypot, isfinite
from statistics import NormalDist

from .multi55 import run


PILOT = 1000
TARGET_BB = .19


def plan(pilot_row, bb, budget=300000):
    """Reserve headroom below the 0.25 BB acceptance threshold."""
    if type(budget) is not int or not PILOT <= budget <= 500000:
        raise ValueError('Main budget must be 1000..500000 draws per action')
    error = pilot_row['standard_error']
    if not (isfinite(error) and error >= 0 and isfinite(bb) and bb > 0):
        raise ValueError('Invalid pilot uncertainty or blind')
    return min(budget, max(PILOT, ceil(PILOT * (error / (TARGET_BB * bb)) ** 2)))


def _key(row):
    return row['action'], row['target']


def _id(row):
    return dict(action=row['action'], target=row['target'])


def ranking(rows):
    """Simultaneous normal intervals over all pairs, including data-selected leaders."""
    result = dict(status='missing_ev', winner=None, comparisons=[], confidence=.95,
                  method='Bonferroni normal approximation; sampling uncertainty only')
    if not rows or any(r['combined_ev'] is None or not isfinite(r['combined_ev']) for r in rows):
        return result
    for row in rows:
        error = row.get('standard_error')
        if type(error) not in (int, float) or not isfinite(error) or error < 0:
            result['status'] = 'high_sampling_error'
            return result
    ordered = sorted(rows, key=lambda r: r['combined_ev'], reverse=True)
    pairs = len(rows) * (len(rows)-1) // 2
    z = NormalDist().inv_cdf(1 - .025 / max(1, pairs))
    best = ordered[0]
    result.update(pair_count=pairs, critical_value=z)
    for other in ordered[1:]:
        gap = best['combined_ev'] - other['combined_ev']
        se = hypot(best['standard_error'], other['standard_error'])
        result['comparisons'].append(dict(leader=_id(best), other=_id(other), gap=gap,
                                          standard_error=se, lower=gap-z*se, upper=gap+z*se))
    if any(r['high_sampling_error'] for r in rows):
        result['status'] = 'high_sampling_error'
    elif any(c['lower'] <= 0 for c in result['comparisons']):
        result['status'] = 'unresolved'
    else:
        result.update(status='separated', winner=_id(best))
    return result


def assemble(pilot, rows, bb, budget=300000):
    """Combine main rows in original menu order. Top-level equity is pilot-only."""
    if pilot['samples'] != PILOT or not pilot['actions'] or pilot.get('big_blind', bb) != bb:
        raise ValueError('Invalid pilot')
    actions = []
    for i, (p, row) in enumerate(zip(pilot['actions'], rows, strict=True)):
        n = plan(p, bb, budget)
        seed = pilot['seed'] + 1000003 * (i+1)
        if (_key(p) != _key(row) or row.get('samples') != n or row.get('seed') != seed):
            raise ValueError('Main action, sample count or seed mismatch')
        se = row['standard_error']
        achieved = isfinite(se) and 0 <= se <= bb / 4
        actions.append(dict(row, samples=n, seed=seed, pilot_se=p['standard_error'],
                            budget_limited=PILOT * (p['standard_error'] / (TARGET_BB * bb)) ** 2 > budget,
                            achieved=achieved, high_sampling_error=not achieved))
    precision = dict(pilot_samples=PILOT, pilot_seed=pilot['seed'], budget=budget,
                     main_samples=sum(a['samples'] for a in actions),
                     target_se=TARGET_BB * bb, threshold=bb/4,
                     achieved=all(a['achieved'] for a in actions),
                     method='Independent per-action main draws. Equity and sampling fields describe the pilot.')
    return dict(pilot, actions=actions, precision=precision, ranking=ranking(actions))


def adaptive(record, *, seed=55, budget=300000, max_raises=3, squid_weights=None):
    pilot = run(record, samples=PILOT, seed=seed, max_raises=max_raises, squid_weights=squid_weights)
    bb = pilot['big_blind']
    rows = []
    for i, p in enumerate(pilot['actions']):
        n = plan(p, bb, budget)
        stream = seed + 1000003 * (i+1)
        main = run(record, samples=n, seed=stream, max_raises=max_raises, focus=_key(p), squid_weights=squid_weights)
        row = next(r for r in main['actions'] if _key(r) == _key(p))
        rows.append(dict(row, samples=main['samples'], seed=main['seed']))
    return assemble(pilot, rows, bb, budget)
