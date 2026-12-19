"""Offline on-demand sampled maximin. The caller explicitly requests this simulation."""
from math import fsum, isfinite

from .cert59 import certify
from .foundation import observed_round
from .lookup59 import PAYMENT, RULES
from .retrieval58 import _hash, _validated


def _check(key, replay):
    profile = replay['legal_rule_profile']
    demo = replay['data_class'] == 'DEMO'
    if (key['game'] != 'classic-squid' or list(key['blinds']) != [3, 6] or key['ante'] != 3
            or replay['game_type'] != 'NLHE' or replay.get('chip_unit', 'chips') != 'chips'
            or replay['rules_status'] != 'VERIFIED' or profile['status'] != 'VERIFIED'
            or profile['variant'] != 'NLHE_3_6_3_CUMULATIVE'
            or profile['short_open_rule'] != 'FULL_INCREMENT'
            or type(profile['fold_without_wager']) is not bool
            or replay.get('strategy_context_status') == 'SUPPLIED_MODEL_RULE_CONFLICT'
            or any(v != RULES[k] for src in key['rules'] for k, v in src.items())):
        raise ValueError('unsupported_or_conflicting_rules')
    status = replay.get('squid_rules_status')
    if status not in ('VERIFIED', 'REVIEWED_MODEL_SUPPLIED', 'UNVERIFIED') and not (demo and status is None):
        raise ValueError('invalid_squid_rules_status')
    if not demo and (replay['data_class'] != 'VERIFIED' or replay.get('rake_rate_bps') != 300
                     or replay.get('rake_cap') != 18 or 'squid_payment_rule' not in replay
                     or 'observed_squid' not in replay):
        raise ValueError('missing_simulation_evidence')
    owners, left = key['owners'], key['remaining_squid']
    if observed_round(owners, left, key['ring'], 6) is None:
        raise ValueError('incomplete_or_conflicting_round')
    for src in (replay, profile, replay.get('strategy_context') or {}):
        if src.get('insurance') or src.get('other_rewards'):
            raise ValueError('conflicting_extras')
        if 'squid_payment_rule' in src:
            rule = src['squid_payment_rule']
            if (not isinstance(rule, dict) or rule.get('status', 'VERIFIED') not in ('VERIFIED', 'USER_CONFIRMED')
                    or {k: v for k, v in rule.items() if k != 'status'} != PAYMENT):
                raise ValueError('conflicting_payment')
        if 'observed_squid' in src and _hash(src['observed_squid']) != _hash(dict(remaining=left, ownership=owners)):
            raise ValueError('conflicting_observation')


def solve(record, *, samples=1024, seed=62):
    """Two independent draws. Holdout tests re-sampling only, not generalization."""
    return _solve(record, samples, seed, None)


def _solve(record, samples, seed, neutral, capture=None):
    result = dict(status='unsupported', formal=False, recommendation=None, platform_verified=False,
                  scope='Offline restricted sampled maximin. No full game or multiplayer equilibrium guarantee.')
    try:
        if type(samples) is not int or not 2 <= samples <= 4194304 or type(seed) is not int or seed < 0:
            raise ValueError('invalid_sampling_parameters')
        b, _, _, key = _validated(record)
        _check(key, b.provenance)
        pre = key['street'] == 'preflop'
        if pre:
            from .matrix59 import solve as draw
        else:
            from .stress59 import solve as draw
        seeds = (seed, seed+1000003)
        if not pre and neutral is not None:
            from .stress59 import _matrix
            first = _matrix(record, samples, seed, neutral)
        else:
            first = draw(record, samples=samples, seed=seed)
        if capture is not None and not pre:
            from .multi55 import run
            from .stress59 import _matrix
            capture['second'] = run(record, samples=samples, seed=seeds[1], paired=True)
            second = _matrix(record, samples, seeds[1], capture['second'])
        else:
            second = draw(record, samples=samples, seed=seeds[1])
        moves = first['moves']
        if (moves != second['moves'] or first.get('voters') != second.get('voters')
                or len(set(map(tuple, moves))) != len(moves)
                or any(not any(kind == k and lo <= amount <= hi and (amount-lo) % step == 0
                               for k, lo, hi, step in key['legal']) for kind, amount in moves)):
            raise ValueError('inconsistent_or_illegal_moves')
        for row, expected in zip((first, second), seeds):
            if (row['seed'] != expected or row['samples'] != samples or len(row['matrix']) != len(moves)
                    or any(len(line) != first['profiles'] for line in row['matrix'])
                    or len(row['errors']) != len(moves) or any(not isfinite(e) or e < 0 for e in row['errors'])):
                raise ValueError('inconsistent_sampling')
        cert, alt = [certify(r['matrix']) for r in (first, second)]
        def mean(column):
            return fsum(x*p for x, p in zip(column, cert['primal']))
        loss = max(0., alt['upper'] - min(map(mean, zip(*second['matrix']))))
        error = max(mean(r['errors']) for r in (first, second))
        stable = samples >= 400 and loss <= 1.5 and error <= 1.5
        result.update(status='stable' if stable else 'unstable',
                      reason='validated_sampled_matrix' if stable else
                             'insufficient_samples' if samples < 400 else 'unstable_sample',
                      fingerprint=_hash(key), street=key['street'], samples=samples, seed=seed,
                      validation_seed=seeds[1], profiles=first['profiles'], gap=cert['gap'],
                      validation_gap=alt['gap'], holdout_loss=loss, weighted_error=error,
                      source_status=b.provenance.get('squid_rules_status'),
                      assumptions=['Flop seen, floor, main first, 3% cap 18. No insurance or extras.',
                                   'Unique main winner may gain squid. Last nonholder pays each holder 6 BB.',
                                   'v52 binary styles per responder, equal future awards, relative to fold/check.'
                                   if pre else 'v57 responses, hero future award weights 0.25/1/4, others equal.'],
                      error_scope='Maximum marginal SE sum' if pre else 'Neutral award column only')
        if capture is not None:
            capture['matrices'] = ((first, cert), (second, alt))
        if stable:
            result['policy'] = [dict(action=k, target=t, probability=p)
                                for (k, t), p in zip(moves, cert['primal'])]
    except (ImportError, OSError, ArithmeticError, ValueError, KeyError, TypeError, IndexError, AttributeError, RuntimeError) as exc:
        result.update(reason=str(exc) or type(exc).__name__)
    return result
