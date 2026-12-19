"""Explicit offline review of frozen evidence. Never certify platform settlement."""
from .g54.poker_math.squid_round import RULE_ID, observed_round
from .lookup59 import PAYMENT, RULES, EXPECTED
from .retrieval58 import _hash

CONTRACT = dict(
    model='squid61', scope='offline_restricted_sampled_maximin', catalog_sha256=EXPECTED,
    table=dict(game='classic-squid', variant='NLHE_3_6_3_CUMULATIVE', seats=9,
               blinds=[3, 6], ante_per_dealt=3, chip_unit='chips'),
    user_rules=dict(squid_rules=RULE_ID, award='unique_main_pot_winner_without_squid',
                    split='no_award', side_pot='no_award', close_at_holders=8,
                    payment=dict(PAYMENT), rake_rate_bps=300, rake_cap=18),
    assumptions=dict(rake_model=RULES['rake_model'], insurance='excluded',
                     other_rewards='excluded', payment_in_table_chips=True,
                     preflop='v52 tight/loose per responding seat, equal future award weights',
                     postflop='hero future award weights 0.25/1/4, others equal, v57 responses'))
_DIGEST = _hash(CONTRACT)


def review(key, replay, contract):
    """Keep legacy flags intact. A passing review applies only to this model."""
    from .evidence61 import verify_evidence
    audit = dict(accepted=False, platform_verified=False, contract_sha256=_DIGEST,
                 source_status=replay.get('squid_rules_status'), checks=[])

    def fail(reason):
        return dict(audit, reason=reason)

    if _hash(contract) != _DIGEST:
        return fail('invalid_model_contract')
    audit['checks'].append('explicit_model_assumptions')
    profile = replay['legal_rule_profile']
    if (key['game'] != 'classic-squid' or list(key['blinds']) != [3, 6]
            or key['ante'] != 3 or replay.get('game_type') != 'NLHE'
            or replay.get('chip_unit') != 'chips' or replay.get('data_class') != 'VERIFIED'
            or key['hero'] != replay.get('hero_seat')
            or not (replay.get('reviewed_player_ids') or {}).get(str(key['hero']))
            or replay.get('rules_status') != 'VERIFIED' or profile.get('status') != 'VERIFIED'
            or profile.get('short_open_rule') != 'FULL_INCREMENT'
            or profile.get('variant') != 'NLHE_3_6_3_CUMULATIVE'
            or replay.get('strategy_context_status') != 'VERIFIED_SOLVER_CONTEXT_UNAVAILABLE'
            or replay.get('squid_rules_status') != 'UNVERIFIED'):
        return fail('outside_review_scope')
    audit['checks'].append('table_and_actor')
    if (replay.get('rake_rate_bps') != 300 or replay.get('rake_cap') != 18
            or any(v != RULES[k] for source in key['rules'] for k, v in source.items())):
        return fail('conflicting_rules')
    if replay.get('squid_payment_rule') != dict(PAYMENT, status='USER_CONFIRMED'):
        return fail('conflicting_squid_payment')
    audit['checks'].append('payment_and_rake_parameters')
    owners, left = key['owners'], key['remaining_squid']
    if observed_round(owners, left, key['ring'], key['blinds'][1]) is None:
        return fail('incomplete_or_conflicting_round')
    obs = replay.get('observed_squid')
    if not isinstance(obs, dict) or _hash(obs) != _hash(dict(remaining=left, ownership=owners)):
        return fail('conflicting_observation')
    audit['checks'].append('nine_seat_observations')
    if not verify_evidence(key, replay):
        return fail('unbound_evidence')
    audit['checks'].append('frozen_replay_evidence')
    return dict(audit, accepted=True, reason='reviewed_simulation_only')
