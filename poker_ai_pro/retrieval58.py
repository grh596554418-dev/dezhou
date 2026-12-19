"""State-keyed offline retrieval for audited NLHE replay prefixes."""
import argparse
import hashlib
import json
from pathlib import Path

from .foundation import derive_limits, LegalActionEngine
from .g54_preflop_approx import audited_snapshot
from .post_baseline53 import prefix
from .multi55 import analyze


_TERMS = {'bet','tree','ranges','rate','cap','rake_model','unit'}
_RULES = dict(rake_rate_bps=300,rake_percent=3,rake_rate=.03,rake_cap=18,
              rake_model='continuous_all_including_split',squid_rules='NONE')


def _rules(replay):
    sources=(replay,replay['legal_rule_profile'],replay.get('strategy_context') or {})
    return [{k:source[k] for k in _RULES if k in source} for source in sources]


def _hash(data):
    packed = json.dumps(data,sort_keys=True,separators=(',',':'),allow_nan=False)
    return hashlib.sha256(packed.encode()).hexdigest()


def _validated(record):
    if record['input_snapshot']['state']['street']=='preflop':
        b,menu=audited_snapshot(record)
        p=derive_limits(b,continuation=True)
    else:
        b,p,_=prefix(record)
        menu=LegalActionEngine().generate(b,derive_limits(b))
    st=b.state
    r=b.provenance
    if r['game'] not in ('standard','classic-squid'):
        raise ValueError('Unsupported game')
    if r['game']=='standard' and (st.squid_remaining not in (None,0)
                                 or 'present' in (st.squid_owners or ())):
        raise ValueError('Conflicting squid evidence')
    board=list(st.visible_cards)
    key=dict(game=r['game'],street=st.street,board=sorted(board[:3])+board[3:],
             cards=sorted(st.hero_cards),dealer=st.dealer,hero=b.hero_seat,
             ring=r['legal_rule_profile']['clockwise_dealt_seats'],
             rules=_rules(r),position=r['position'],variant=r['legal_rule_profile']['variant'],
             blinds=r['blinds'],ante=r['ante'],
             active=sorted(p['active']),remaining=sorted(p['remaining'].items()),pot=st.pot,
             owners=st.squid_owners,remaining_squid=st.squid_remaining,
             route=[(e.street,e.seat,e.kind,e.amount) for e in b.ledger.entries],
             legal=[(x['action_type'],x['min_amount'],x['max_amount'],x['step']) for x in menu])
    return b,p,menu,key


def _lookup(b,p,menu,contract):
    st,r,h=b.state,b.provenance,b.hero_seat
    def miss(reason):
        return dict(level='miss',reason=reason)
    if r['game']!='standard':
        return miss('game_not_standard')
    if st.street!='river':
        return miss('not_river')
    if len(b.ledger.dealt)!=2 or len(p['active'])!=2:
        return miss('not_heads_up_from_deal')
    if h!=r['big_blind'] or h==st.dealer or r['position']!='BB':
        return miss('not_first_oop')
    if not isinstance(contract,dict) or not _TERMS<=contract.keys():
        return miss('explicit_subgame_required')
    if any(v!=_RULES[k] for source in _rules(r) for k,v in source.items()):
        return miss('conflicting_rules')
    if set(p['remaining'].values())!={600}:
        return miss('stack_mismatch')
    if st.pot not in (60,120,240):
        return miss('pot_mismatch')
    opening=(st.pot-6)//2
    expected=[('preflop',st.dealer,'wager',opening-3),('preflop',h,'wager',opening-6)]
    expected.extend((street,s,'check',0) for street in ('flop','turn') for s in (h,st.dealer))
    observed=[(e.street,e.seat,e.kind,e.amount) for e in b.ledger.entries if e.kind not in ('ante','blind')]
    if observed!=expected or [x['kind'] for x in r['panel_route']]!=['raise','call']+['check']*4:
        return miss('route_mismatch')
    target=contract['bet']
    if (not any(x['action_type']=='CHECK' for x in menu) or type(target)!=int
            or not any(x['action_type']=='BET' and x['min_amount']<=target<=x['max_amount']
                       and (target-x['min_amount'])%x['step']==0 for x in menu)):
        return miss('illegal_tree')
    context=dict(street=st.street,board=list(st.visible_cards),pot=st.pot,stack=p['remaining'][h],
                 bb=r['blinds'][1],sb=r['blinds'][0],ante=r['ante'],game='chips',dealt=2,
                 active=2,actor='OOP',route=f'open_to_{opening}/call/check-check/check-check')
    context.update({k:contract[k] for k in _TERMS})
    if contract.keys()!=_TERMS and _hash(contract)!=_hash(context):
        return miss('contract_state_mismatch')
    from .catalog58 import lookup
    return lookup(dict(context,hero_cards=list(st.hero_cards)))


_DEFAULT = object()


def retrieve(record,*,contract=None,samples=_DEFAULT,seed=58,generalize=False,max_samples=None,review=False,epsilon=0.30):
    """A supplied contract requests a restricted subgame, never the unrestricted table."""
    if review:
        from .review64 import check_options, describe, unavailable
        check_options(generalize, epsilon)
    if samples is _DEFAULT:
        samples = 1024 if generalize else 32
    if max_samples is not None:
        if (generalize is not True or type(max_samples) is not int or
                type(samples) is not int or not 2 <= samples <= max_samples <= 500000):
            raise ValueError('Expected generalize=True and 2 <= samples <= max_samples <= 500000')
        from .precision63 import refine
        def query(n, start):
            return retrieve(record,contract=contract,samples=n,seed=start,generalize=True,review=review,epsilon=epsilon)
        out = refine(query(samples,seed),max_samples,query)
        if review and 'precision' in out:
            from .review64 import include_review_cost
            include_review_cost(out)
        return out
    result=dict(level='L4',reason='invalid_prefix',match_reason='unverified_prefix',
                fingerprint=None,math_level=None,math=None,match=None,recommendation=None)
    if review:
        result['review']=unavailable('requires_supported_conditional_math')
    try:
        b,p,menu,key=_validated(record)
        result['fingerprint']=_hash(key)
        result['query_fingerprint']=_hash([key,contract])
        result['scope']=dict(street=b.state.street,dealt=len(b.ledger.dealt),
                             active=len(p['active']),game=b.provenance['game'])
        if isinstance(contract,dict) and contract.get('model')=='squid61':
            from .lookup59 import lookup
            match=lookup(key,b.provenance,contract=contract)
            result.update(rule_review=match['rule_review'],formal=False)
        elif contract=={'model':'squid59'}:
            from .lookup59 import lookup
            match=lookup(key,b.provenance)
            if 'counterfactual' in match:
                result['counterfactual']=match['counterfactual']
        else:
            match=_lookup(b,p,menu,contract)
        result['match_reason']=match['reason']
        if match['level'] in ('L1','L2'):
            result.update(level=match['level'],reason=match['reason'],match=match,
                          scope_limit=match.get('scope','Restricted OOP river tree only. Not a full-table policy.'))
            return result
        if generalize is True and (type(samples) is not int or not 2 <= samples <= 4194304
                                   or type(seed) is not int or seed < 0):
            result.update(reason='invalid_sampling_parameters')
            return result
        math=analyze(record,samples=samples,seed=seed,**({'paired':True} if review else {}))
        if math['status']!='approximate' or not math['actions']:
            result.update(reason=math.get('reason','math_unavailable'))
            return result
        result.update(math=math,math_level='L3')
        if any(row['combined_ev'] is None for row in math['actions']):
            result.update(reason='incomplete_squid')
        else:
            result.update(level='L3',reason='conditional_math')
            if generalize is True:
                from .general62 import evaluate
                capture={} if review else None
                g=evaluate(record,key,b.provenance,math,contract,match,samples,seed,capture)
                result['generalization']=g
                if review:
                    result['review']=describe(record,math,g,capture,epsilon)
    except (ValueError,TypeError,KeyError,AttributeError,IndexError,ArithmeticError,OSError) as exc:
        result['detail']=str(exc)
    if review and result.get('math'):
        result['math'].pop('paired',None)
    return result


def subgame(family,problem):
    """A restricted research query carries no complete table state for fallback."""
    out=dict(level='L4',family=family,recommendation=None,scope='explicit_subgame_only',
             match=None,reason='unsupported_family')
    try:
        if family=='push52':
            from .push58 import lookup
        elif family=='post54':
            from .subgame58 import lookup
        elif family=='river9':
            from .catalog58 import lookup
        else:
            return out
        match=lookup(problem)
        if match['level'] in ('L1','L2'):
            out.update(level=match['level'],match=match)
        out['reason']=match.get('reason','restricted_lookup')
    except (ValueError,TypeError,KeyError,AttributeError,IndexError,ArithmeticError,OSError) as exc:
        out.update(reason='invalid_subgame',detail=str(exc))
    return out


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('snapshot',type=Path)
    mode=cli.add_mutually_exclusive_group()
    mode.add_argument('--contract',type=Path)
    mode.add_argument('--family',choices=['push52','post54','river9'])
    cli.add_argument('--generalize',action='store_true',help='Offline L3 simulation only, with floor/main-first flop rake and no insurance or extras')
    cli.add_argument('--review',action='store_true',help='Offline paired action losses with --generalize')
    cli.add_argument('--epsilon',type=float,help='Near-optimal tolerance in chips (default 0.30)')
    cli.add_argument('--samples',type=int,default=_DEFAULT,help='Draws per run, default 32 or 1024 with --generalize')
    cli.add_argument('--max-samples',type=int,help='Per-run cap for one independent confirmation after an unstable pilot')
    cli.add_argument('--seed',type=int,default=58)
    args=cli.parse_args()
    if args.epsilon is not None and not args.review:
        cli.error('--epsilon requires --review')
    epsilon=0.30 if args.epsilon is None else args.epsilon
    if args.review:
        from .review64 import check_options
        try:
            check_options(args.generalize,epsilon)
        except ValueError as exc:
            cli.error(str(exc))
    if args.generalize and args.family:
        cli.error('--generalize requires a complete snapshot')
    if args.max_samples is not None and (not args.generalize or not
            2 <= (1024 if args.samples is _DEFAULT else args.samples) <= args.max_samples <= 500000):
        cli.error('Expected --generalize and 2 <= samples <= max-samples <= 500000')
    data=json.loads(args.snapshot.read_bytes())
    report=subgame(args.family,data) if args.family else retrieve(
        data,review=args.review,epsilon=epsilon,samples=args.samples,seed=args.seed,generalize=args.generalize,max_samples=args.max_samples,
        contract=json.loads(args.contract.read_bytes()) if args.contract else None)
    print(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False))
