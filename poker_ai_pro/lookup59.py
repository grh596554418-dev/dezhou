"""Read-only lookup for the explicitly requested sampled squid subgame."""
import json
from hashlib import sha256
from pathlib import Path
from math import fsum,isfinite
from functools import lru_cache
from .cert59 import verify
from .g54.poker_math.squid_round import RULE_ID

ASSET=Path(__file__).resolve().parents[1]/'poker_ai_pro_reports/squid59.json'
EXPECTED='6daf6c064a5bf412e0c75d94aa15018308f8220d23a81ae03881e77852382b3e'
PAYMENT=dict(timing='round_end',payer='sole_player_without_squid',
             recipients='players_with_squid',amount_per_recipient=6,unit='BB')
RULES=dict(rake_rate_bps=300,rake_percent=3,rake_rate=.03,rake_cap=18,
           rake_model='floor_main_first_flop_seen',squid_rules=RULE_ID)


@lru_cache(maxsize=1)
def _read(raw,digest):
    if sha256(raw).hexdigest()!=digest:
        raise ValueError('Unverified matrix catalog')
    return json.loads(raw)


def _valid(row,key,left):
    moves=row['moves']
    if (len(moves)!=len(row['matrix']) or len(row['errors'])!=len(moves)
            or len(set(map(tuple,moves)))!=len(moves)
            or row['active']!=len(key['active']) or row['street']!=key['street']
            or row['left']!=left or row['profiles']!=len(row['matrix'][0])
            or row['samples']<2 or row['seed']==row['validation_seed']):
        raise ValueError('Matrix metadata mismatch')
    for kind,target in moves:
        if type(target)!=int or not any(kind==a and lo<=target<=hi and (target-lo)%step==0
                                        for a,lo,hi,step in key['legal']):
            raise ValueError('Action outside legal menu')
    verify(row['matrix'],row['cert'])
    if any(not isfinite(e) or e<0 for e in row['errors']):
        raise ValueError('Invalid sample uncertainty')
    weighted=fsum(p*e for p,e in zip(row['cert']['primal'],row['errors']))
    return (row['eligible'] is True and 0<=row['holdout_loss']<=1.5
            and weighted<=row['weighted_error']+1e-8 and 0<=row['weighted_error']<=1.5)


def lookup(key,replay,*,contract=None):
    audit=None
    if contract is not None:
        from .review61 import review
        audit=review(key,replay,contract)
        if not audit['accepted']:
            return dict(level='miss',reason=audit['reason'],rule_review=audit)
    result=_lookup(key,replay,audit)
    if audit is not None:
        result.update(rule_review=audit,formal=False)
    return result


def _lookup(key,replay,audit):
    from .retrieval58 import _hash
    def miss(reason,**kwargs):
        return dict(level='miss',reason=reason,**kwargs)
    if (key['game']!='classic-squid' or set(key['ring'])!=set(range(1,10))
            or list(key['blinds'])!=[3,6] or key['ante']!=3):
        return miss('outside_squid59')
    if any(v!=RULES[k] for rules in key['rules'] for k,v in rules.items()):
        return miss('conflicting_rules')
    profile=replay['legal_rule_profile']
    if (replay.get('rules_status')!='VERIFIED' or profile.get('status')!='VERIFIED'
            or profile.get('short_open_rule')!='FULL_INCREMENT'
            or profile.get('variant')!='NLHE_3_6_3_CUMULATIVE'
            or replay.get('strategy_context_status')=='SUPPLIED_MODEL_RULE_CONFLICT'):
        return miss('conflicting_rules')
    for source in (replay,profile,replay.get('strategy_context') or {}):
        if 'squid_payment_rule' in source:
            rule=source['squid_payment_rule']
            if (not isinstance(rule,dict) or any(rule.get(k)!=v for k,v in PAYMENT.items())
                    or set(rule)-set(PAYMENT)-{'status'} or
                    rule.get('status','VERIFIED') not in ('USER_CONFIRMED','VERIFIED')):
                return miss('conflicting_squid_payment')
    owners=key['owners'] or ()
    if len(owners)!=9 or set(owners)-{'present','absent'}:
        return miss('missing_owners')
    remaining=key['remaining_squid']
    left=8-owners.count('present')
    if left<1 or (remaining is not None and (type(remaining)!=int or left!=remaining)):
        return miss('conflicting_count')
    obs=replay.get('observed_squid')
    if obs is not None:
        if not isinstance(obs,dict):
            return miss('invalid_observation')
        count=obs.get('remaining')
        report=obs.get('ownership')
        if ((count is not None and (type(count)!=int or count!=left)) or
                (report is not None and (len(report)!=9 or any(x is not None and x!=y for x,y in zip(report,owners))))):
            return miss('conflicting_observation')
    status=replay.get('squid_rules_status')
    if audit is None and status not in ('VERIFIED','REVIEWED_MODEL_SUPPLIED') and (
            status is not None or replay.get('data_class')!='DEMO'):
        if remaining is not None or status not in ('UNVERIFIED',None):
            return miss('unverified_squid_rules')
    token=_hash(dict(key,remaining_squid=left))
    try:
        row=_read(ASSET.read_bytes(),EXPECTED).get(token)
        if row and profile.get('fold_without_wager') is not row.get('fold_without_wager',False):
            return miss('conflicting_fold_rule')
        valid=row is not None and _valid(row,key,left)
    except (OSError,ValueError,KeyError,TypeError,IndexError,ArithmeticError,AttributeError):
        return miss('invalid_squid59_asset')
    if remaining is None:
        return miss('unverified_remaining',counterfactual=dict(inferred=True,remaining=left,
                    case_found=row is not None,eligible=valid))
    if not valid:
        return miss('unstable_sample' if row is not None else 'outside_catalog')
    return dict(level='L1',reason='restricted_sampled_maximin',node_id=token,
                policy=[dict(action=k,target=t,probability=p) for (k,t),p in zip(row['moves'],row['cert']['primal'])],
                origin=row['origin'],samples=row['samples'],weighted_error=row['weighted_error'],
                holdout_loss=row['holdout_loss'],gap=row['cert']['gap'],scope=row['scope'],
                assumptions=row['columns'],formal=False)
