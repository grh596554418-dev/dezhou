"""Offline postflop payoff matrix. Columns vary future award propensities only.

All actions reuse one set of trajectories. Reported standard errors describe
the neutral column only. No equilibrium or statistical fit is implied.
"""
from math import fsum, isclose, isfinite

from .foundation import observed_round
from .multi55 import run
from .pf_pay52 import continuations


SCALES = (.25, 1, 4)


def solve(record, *, samples=1024, seed=59):
    return _matrix(record, samples, seed, None)


def _matrix(record, samples, seed, result):
    # Only the offline retrieval pipeline supplies a neutral run from this query.
    if type(seed) is not int or seed < 0:
        raise ValueError('Invalid draw seed')
    try:
        snap = record['input_snapshot']
        state, replay = snap['state'], snap['replay']
        ring = replay['legal_rule_profile']['clockwise_dealt_seats']
        fish = observed_round(state['squid_owners'], state['squid_remaining'],
                              ring, replay['blinds'][1])
        if (not fish or replay['game'] != 'classic-squid'
                or state['street'] not in ('flop', 'turn', 'river')):
            raise ValueError('Expected a complete nine-seat classic postflop state')
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError('Missing squid evidence') from exc

    if result is None:
        result = run(record, samples=samples, seed=seed)
    elif (result['status'] != 'approximate' or result['samples'] != samples
          or result['seed'] != seed or result['street'] != state['street']
          or result['squid']['hero'] != replay['hero_seat']):
        raise ValueError('Mismatched neutral trajectory sample')
    info = result['squid']
    hero = info['hero']
    actions = result['actions']
    moves = [[a['action'], a['target']] for a in actions]
    ref = moves.index(list(info['reference']))
    errors = [a['standard_error'] for a in actions]
    probs = []
    for a in actions:
        award = a['squid']['award']
        row = [a['squid']['no_award']] + [award[s] for s in range(1, 10)]
        if not isclose(fsum(row), 1.) or any(not 0 <= p <= 1 for p in row):
            raise ArithmeticError('Invalid award distribution')
        probs.append(row)

    matrix = [[] for _ in actions]
    for scale in SCALES:
        weights = [1] * 9
        weights[hero-1] = scale
        _, values = continuations(fish, weights)
        for i, a in enumerate(actions):
            delta = fsum((p - q) * values[s][hero]
                         for s, (p, q) in enumerate(zip(probs[i], probs[ref])))
            # Only squid transfers are reference-relative. Check has chip value.
            matrix[i].append(a['chip_ev'] + delta)

    for row, action, error in zip(matrix, actions, errors):
        if (not all(map(isfinite, row)) or not isfinite(error) or error < 0
                or not isclose(row[1], action['combined_ev'], abs_tol=1e-7)):
            raise ArithmeticError('Inconsistent neutral payoff or sampling error')
    return dict(moves=moves, matrix=matrix, errors=errors, samples=samples,
                seed=seed, profiles=len(SCALES))
