"""Restricted nine-seat squid preflop utility matrices. Offline simulation only."""
import numpy as np

from .pf_refine52 import setup, batch, Cash, sample
from .foundation import LegalActionEngine, derive_limits


def solve(record, *, samples=4096, seed=59):
    """Rows are legal hero moves, columns all binary style profiles in voter order.

    Use the same draws for all moves. Fold/check is subtracted within each column.
    Batch moments omit cross-products, so bound the estimated paired standard
    error by the sum of the two marginal SEs (Cauchy-Schwarz).
    """
    if type(samples) is not int or not 2 <= samples <= 4194304:
        raise ValueError('Invalid preflop budget')
    if type(seed) is not int or seed < 0:
        raise ValueError('Expected nonnegative integer seed')
    b, players, moves, _, _, dist, idx, voters = setup(record)
    cash = Cash(b, players)
    if not cash.fish or len(b.ledger.dealt) != 9 or tuple(b.provenance['blinds']) != (3, 6) or b.provenance['ante'] != 3:
        raise ValueError('Expected complete nine-seat 3/6/3 classic squid state')
    menu = LegalActionEngine().generate(b, derive_limits(b))
    for kind, amount in moves:
        if not any(a['action_type'] == kind and a['min_amount'] <= amount <= a['max_amount']
                   and (amount-a['min_amount']) % a['step'] == 0 for a in menu):
            raise ValueError('Illegal restricted action')
    refs = [i for i, (kind, _) in enumerate(moves) if kind in ('FOLD', 'CHECK')]
    if len(refs) != 1 or len(set(moves)) != len(moves):
        raise ValueError('Ambiguous action menu')
    ref = refs[0]
    m, profiles = len(players), 1 << len(voters)
    rng = np.random.default_rng(seed)
    totals = np.zeros((len(moves), profiles, m+6))
    for done in range(0, samples, 4096):
        n = min(4096, samples-done)
        pairs, ranks = sample(rng, tuple(b.state.hero_cards), [x[0] for x in dist[1:]], n)
        values = np.empty((n, m))
        values[:, 0] = dist[0][1][idx]
        for j in range(1, m):
            values[:, j] = dist[j][1][pairs[:, j-1]]
        for i, move in enumerate(moves):
            part = batch(b, cash, move, values, ranks, voters)
            if part.shape != totals[i].shape or not np.all(part[:, m] == n):
                raise ArithmeticError('Incomplete response matrix')
            totals[i] += part
    if not np.isfinite(totals).all() or not np.all(totals[:, :, m] == samples):
        raise ArithmeticError('Invalid payoff moments')
    means = totals[:, :, 0] / samples
    matrix = means - means[ref]
    se = np.sqrt(np.maximum(0, totals[:, :, m+1]/samples-means**2)/(samples-1))
    errors = (se + se[ref]).max(axis=1)
    errors[ref] = 0.
    if not np.isfinite(matrix).all() or not np.isfinite(errors).all():
        raise ArithmeticError('Nonfinite increments')
    return dict(moves=list(map(list, moves)), matrix=matrix.tolist(), errors=errors.tolist(),
                samples=samples, seed=seed, profiles=profiles, voters=[players[v+1] for v in voters],
                error_method='max over columns of summed marginal SEs; reference exactly zero')
