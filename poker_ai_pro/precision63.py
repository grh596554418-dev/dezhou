"""One optional, independent confirmation. Budget applies per draw, not cumulatively."""
from math import ceil, sqrt


def _target(g, cap):
    n = g['samples']
    # Sampling error scales approximately as 1/sqrt(n). Target 80% of the
    # original cutoffs as planning margin only. Never relax the release tests.
    factor = sqrt(2)
    if 'weighted_error' in g:
        factor = max(factor, g['weighted_error']/1.2)
        if g['holdout_loss'] > 1.5:
            return cap  # Strategically conflicting draws need the full budget.
    else:
        winner = None
        for rows in g['intervals']:
            best = max(rows, key=lambda a: a['ev'])
            move = best['action'], best['target']
            if winner is not None and winner != move:
                return cap
            winner = move
            factor = max(factor, best['se']/1.2)
            for other in rows:
                if other is best:
                    continue
                gap = best['ev'] - other['ev']
                if gap <= 0:
                    return cap
                width = best['ev'] - best['low'] + other['high'] - other['ev']
                factor = max(factor, width/(.8*gap))
    return min(cap, max(400, ceil(min(cap, n*factor*factor))))


def refine(pilot, cap, rerun):
    """Do not pool pilot and confirmation. Keep only the final run's math and policy."""
    g = pilot.get('generalization', {})
    if g.get('status') not in ('stable', 'unstable'):
        return pilot
    extra = pilot['scope']['game']=='classic-squid' and pilot['scope']['street']=='preflop'
    def summary(row):
        return {k:row[k] for k in ('samples','seed','validation_seed','status','reason',
                                    'weighted_error','holdout_loss','lower_gaps') if k in row}
    n = g['samples']
    result = pilot
    confirmation = None
    cost = (2+int(extra))*n
    if g['status']=='unstable' and cap>=400 and cap>n:
        n = _target(g, cap)
        seed = max(g['seed'],g['validation_seed'])+1000003
        result = rerun(n, seed)
        confirmation = dict(samples=n, seed=seed, validation_seed=seed+1000003,
                            status='unavailable', reason=result.get('reason'))
        confirmation.update(summary(result.get('generalization', {})))
        cost += (2+int(extra))*n
    result['precision'] = dict(pilot=summary(g), confirmation=confirmation,
                               max_samples=cap, at_cap=n==cap, planned_draws=cost,
                               unit='Per-run cap. Planned draws include pilot, validation, and separate preflop squid chip rollout.')
    return result
