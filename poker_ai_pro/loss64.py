"""Offline regret relative to the best pure action in the same rollout model."""
from math import isclose, isfinite
from statistics import NormalDist


def _number(x):
    if type(x) not in (int, float) or not isfinite(x):
        raise ValueError("invalid_number")
    return float(x)


def _read(run):
    n, seed = run['samples'], run['seed']
    if (type(n) is not int or n < 2 or type(seed) is not int or seed < 0
            or run.get('status', 'approximate') != 'approximate'):
        raise ValueError('invalid_run')
    moves, values, pairs = [], [], {}
    for row in run['actions']:
        a, t = row['action'], row['target']
        if not isinstance(a, str) or not a or type(t) is not int or t < 0 or (a,t) in moves:
            raise ValueError('invalid_or_duplicate_move')
        moves.append((a,t))
        values.append(_number(row['combined_ev']))
    if len(moves) < 2:
        raise ValueError('insufficient_actions')
    for p in run['paired']:
        i, j = p['i'], p['j']
        if type(i) is not int or type(j) is not int or not 0 <= i < j < len(moves) or (i,j) in pairs:
            raise ValueError('invalid_or_duplicate_pair')
        d, se = _number(p['delta']), _number(p['se'])
        if se < 0 or not isclose(d, values[i]-values[j], abs_tol=1e-7, rel_tol=1e-9):
            raise ValueError('inconsistent_pair')
        pairs[i,j] = d,se
    if len(pairs) != len(moves)*(len(moves)-1)//2:
        raise ValueError('missing_pairs')
    return moves,pairs


def summarize(first, second, *, epsilon=0.30):
    """Call with independent draws of the same state, rules, ranges and menu."""
    out = dict(classification='unavailable', near_optimal=[], losses=[], paired=[],
               formal=False, recommendation=None, unit='chips',
               assumptions=[
                   'Same rollout state and response model, independent seeds. Delta is EV[i] minus EV[j].',
                   'Approximate 95% simultaneous normal intervals with Bonferroni over both runs and all pairs.',
                   'Sample-weighted point estimates and envelope of both intervals. Sampling error only.',
                   'Regret versus best pure candidate in this rollout, not equilibrium or matrix exploitability.'])
    try:
        eps = _number(epsilon)
        if eps < 0:
            raise ValueError('negative_epsilon')
        moves, a = _read(first)
        other, b = _read(second)
        if moves != other or any(first.get(k) != second.get(k) for k in
                ('street','dealt','big_blind','active','positions','assumptions')):
            raise ValueError('incompatible_runs')
        if first['seed'] == second['seed']:
            raise ValueError('repeated_seed')
        ns = [first['samples'],second['samples']]
        z = NormalDist().inv_cdf(1 - .05/(4*len(a)))
        losses = [dict(action=k,target=t,estimate=0.,low=0.,high=0.) for k,t in moves]
        pairs = []
        mismatch = False
        strict = set(range(len(moves)))
        for i,j in sorted(a):
            runs = [dict(delta=d,se=s,low=_number(d-z*s),high=_number(d+z*s))
                    for d,s in (a[i,j],b[i,j])]
            lo = min(r['low'] for r in runs)
            hi = max(r['high'] for r in runs)
            if max(r['low'] for r in runs) > min(r['high'] for r in runs)+1e-9:
                mismatch = True
            d = _number(sum(r['delta']*n for r,n in zip(runs,ns))/sum(ns))
            if lo <= 0:
                strict.discard(i)
            if hi >= 0:
                strict.discard(j)
            pairs.append(dict(i=i,j=j,delta=d,low=lo,high=hi,runs=runs))
            # Including the candidate itself gives a lower bound of zero.
            for idx,point,lower,upper in ((i,-d,-hi,-lo),(j,d,lo,hi)):
                row = losses[idx]
                row['estimate'] = max(row['estimate'],point)
                row['low'] = max(row['low'],lower)
                row['high'] = max(row['high'],upper)
        out.update(classification='insufficient', losses=losses, paired=pairs,
                   epsilon=eps, z=z, seeds=[first['seed'],second['seed']], samples=ns)
        if min(ns)<400 or mismatch:
            out['reason'] = 'inconsistent_runs' if mismatch else 'insufficient_samples'
            return out
        near = [dict(action=x['action'],target=x['target']) for x in losses if x['high']<=eps]
        if len(near)>1:
            out.update(classification='near_optimal',reason='multiple_bounded_losses',near_optimal=near)
        elif len(near)==1 and strict:
            out.update(classification='clear_best', reason='strict_separation',near_optimal=near)
        else:
            out.update(reason='unresolved_comparisons', near_optimal=near)
    except (ValueError, KeyError, TypeError, ArithmeticError, AttributeError) as exc:
        out['reason'] = str(exc)
    return out
