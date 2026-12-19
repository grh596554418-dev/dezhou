"""Opt-in offline approximation, separate from both catalog hits and recommendations."""
from math import isfinite
from statistics import NormalDist

from .multi55 import analyze

_RULES = dict(rake_rate_bps=300, rake_percent=3, rake_rate=.03, rake_cap=18,
              rake_model='floor_main_first_flop_seen', squid_rules='NONE')


def unsupported(reason):
    return dict(status='unsupported', reason=reason, formal=False, recommendation=None)


def _ordinary(key, replay):
    profile = replay['legal_rule_profile']
    if (key['game'] != 'standard' or not 2 <= len(key['ring']) <= 9
            or not 2 <= len(key['active']) <= len(key['ring'])
            or list(key['blinds']) != [3, 6] or key['ante'] != 3
            or replay.get('game_type') != 'NLHE' or replay.get('chip_unit', 'chips') != 'chips'
            or replay.get('rules_status') != 'VERIFIED' or profile.get('status') != 'VERIFIED'
            or profile.get('short_open_rule') != 'FULL_INCREMENT'
            or profile.get('variant') != 'NLHE_3_6_3_CUMULATIVE'
            or replay.get('strategy_context_status') == 'SUPPLIED_MODEL_RULE_CONFLICT'):
        return False
    for source in (replay, profile, replay.get('strategy_context') or {}):
        if any(source.get(k, v) != v for k, v in _RULES.items()):
            return False
        if source.get('squid_payment_rule') or source.get('insurance') or source.get('other_rewards'):
            return False
        obs = source.get('observed_squid') or {}
        if obs.get('remaining') not in (None, 0) or 'present' in (obs.get('ownership') or ()):
            return False
    return True


def _intervals(run, legal, z):
    out = {}
    for row in run['actions']:
        move = action, target = row['action'], row['target']
        ev, se = row['combined_ev'], row['standard_error']
        if (move in out or not isfinite(ev) or not isfinite(se) or se < 0
                or not any(action == kind and low <= target <= high and (target-low) % step == 0
                           for kind, low, high, step in legal)):
            raise ValueError('invalid_action_estimate')
        out[move] = dict(action=action, target=target, ev=ev, se=se, low=ev-z*se, high=ev+z*se)
    return out


def _compare(record, key, first, samples, seed, capture):
    # Marginal intervals need no independence between actions sharing trajectories.
    # Bonferroni across both runs and both tails. CLT approximation, not a guarantee.
    n = len(first['actions'])
    if n < 2:
        return unsupported('insufficient_actions')
    z = NormalDist().inv_cdf(1-.05/(4*n))
    check_seed = abs(seed)+1000003
    second = analyze(record, samples=samples, seed=check_seed,
                     **({'paired': True} if capture is not None else {}))
    if capture is not None:
        capture['second'] = second
    if second['status'] != 'approximate':
        return unsupported('validation_unavailable')
    a, b = [_intervals(run, key['legal'], z) for run in (first, second)]
    if a.keys() != b.keys():
        return unsupported('inconsistent_action_set')
    best = max(a, key=lambda m: a[m]['ev'])
    gaps = [run[best]['low']-max(x['high'] for m, x in run.items() if m != best)
            for run in (a, b)]
    stable = (samples >= 400 and min(gaps) > 0
              and max(run[best]['se'] for run in (a, b)) <= 1.5
              and max(run[best]['low'] for run in (a, b)) <= min(run[best]['high'] for run in (a, b)))
    out = dict(status='stable' if stable else 'unstable', formal=False, recommendation=None,
               model='restricted_rollout_ev', samples=samples, seed=seed, validation_seed=check_seed,
               assumptions=first['assumptions'], limits=first['limits'],
               method='Approximate simultaneous 95% normal intervals, Bonferroni across both runs. Sampling uncertainty only. No equilibrium claim.',
               intervals=[list(a.values()), list(b.values())], lower_gaps=gaps,
               reason='replicated_separation' if stable else
                      'insufficient_samples' if samples < 400 else 'insufficient_separation_or_precision')
    if stable:
        out['policy'] = [dict(action=best[0], target=best[1], probability=1.)]
    return out


def evaluate(record, key, replay, first, contract, match, samples, seed, capture=None):
    try:
        if type(samples) is not int or not 2 <= samples <= 4194304 or type(seed) is not int or seed < 0:
            return unsupported('invalid_sampling_parameters')
        if contract is not None and not (match.get('rule_review', {}).get('accepted') is True
                and match['reason'] in ('outside_catalog', 'unstable_sample')):
            return unsupported('unresolved_explicit_contract')
        if key['game'] == 'classic-squid':
            from .dynamic62 import _solve
            return _solve(record, samples, seed, first, capture)
        if not _ordinary(key, replay):
            return unsupported('unsupported_or_conflicting_rules')
        return _compare(record, key, first, samples, seed, capture)
    except (ImportError, OSError, ValueError, ArithmeticError, KeyError, TypeError,
            AttributeError, IndexError, RuntimeError) as exc:
        return unsupported(str(exc))
