"""Paired losses for offline replay. Never used as a strategy gate."""
from math import isfinite


def check_options(generalize, epsilon):
    if generalize is not True:
        raise ValueError('--review requires --generalize')
    if type(epsilon) not in (float, int) or epsilon < 0 or not isfinite(epsilon):
        raise ValueError('Expected a finite nonnegative epsilon in chips')


def unavailable(reason):
    return dict(classification='unavailable',reason=reason,formal=False,
                recommendation=None,near_optimal=[],losses=[])


def include_review_cost(out):
    # For squid preflop, matrix runs have no paired rollout observations.
    # One extra neutral validation run is needed in every reviewed round.
    scope=out['scope']
    if scope['game']=='classic-squid' and scope['street']=='preflop':
        precision=out['precision']
        precision['planned_draws']+=sum(r['samples'] for r in
                (precision['pilot'],precision['confirmation']) if r)
        precision['unit']+=' Includes a second neutral preflop rollout per round.'


def _matrix_report(matrices, holdout):
    runs=[]
    for matrix,cert in matrices:
        pure=[]
        for (action,target),values in zip(matrix['moves'],matrix['matrix']):
            floor=min(values)
            pure.append(dict(action=action,target=target,worst_case=floor,
                             loss=max(0.,cert['lower']-floor)))
        runs.append(dict(seed=matrix['seed'],mixed_floor=cert['lower'],
                         certificate_gap=cert['gap'],pure=pure))
    return dict(runs=runs,holdout_loss=holdout,
                scope='Restricted sampled maximin in chips. Pure worst cases compared to each fitted mixed floor. '
                      'Holdout compares the first mix on the second matrix to its certified upper value. '
                      'No sampling intervals for these matrix losses.')


def describe(record, first, g, capture, epsilon):
    if g['status'] not in ('stable','unstable'):
        return unavailable(g['reason'])
    from .loss64 import summarize
    if 'second' not in capture:
        from .multi55 import analyze
        capture['second']=analyze(record,samples=g['samples'],seed=g['validation_seed'],paired=True)
    out=summarize(first,capture['second'],epsilon=epsilon)
    out.update(scope='Pure actions only. Fixed response model, equal future squid award weights if applicable. '
                     'This classification excludes maximin uncertainty and cannot authorize a policy.',
               formal=False,recommendation=None)
    if 'matrices' in capture:
        out['maximin']=_matrix_report(capture['matrices'],g['holdout_loss'])
    return out
