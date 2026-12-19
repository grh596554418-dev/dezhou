"""Offline v54 model adapter. No inference reads the reference library."""
from functools import lru_cache
import json
import numpy as np
from .pf_ranges import COMBOS
from .post_hu53 import representatives
from .post_range53 import _features
from .model54 import estimate
from .response54 import INDEX
from .seat_rules import rotate_after


def analyze_game(spot,*,deep=False):
    """Explicit range problem, no hidden results or future cards consumed."""
    keys=('hero','villain','pot_bb','bets_bb','board','effective_bb','hero_weights','villain_weights')
    query={k:spot[k] for k in keys if k in spot}
    result=estimate(query)
    if deep:
        if 'hero_weights' in query or 'villain_weights' in query:
            raise ValueError('The multi-street solver requires uniform compatible combinations')
        from .deep54 import solve
        result['multi_street']=solve(query)
    return result


@lru_cache(64)
def policy(board,left,right,pot,targets,cap):
    return estimate(dict(board=board,hero=left,villain=right,pot_bb=pot,bets_bb=list(targets),
                         effective_bb=cap),tolerance=.003)


def prepare(bound,initial,weights,choices):
    """Project the local response onto unrepresented hands by current strength and draws."""
    h=bound.hero_seat
    state=bound.state
    order=rotate_after(bound.provenance['legal_rule_profile']['clockwise_dealt_seats'],state.dealer)
    live=[s for s in order if s in weights]
    if len(live)!=2 or initial['high'] or live[-1]!=h:
        return {},dict(status='outside_checked_to_hero_tree')
    v=live[0]
    if v not in initial['acted']:
        return {},dict(status='no_checked_prefix')
    bb=bound.ledger.big_blind
    cap=min(initial['remaining'][h],initial['remaining'][v])
    prices=sorted({min(x,cap) for kind,x in choices if kind in ('BET','ALL_IN') and min(x,cap)>0})
    if not prices:
        return {},dict(status='no_remaining_wager')
    board=state.visible_cards
    try:
        left=representatives(board,weights[h])
        right=representatives(board,weights[v])
        target=tuple(t/bb for t in prices)
        result=policy(board,left,right,state.pot/bb,target,cap/bb)
        from .deep54 import lookup
        prior=lookup(state.street,cap/state.pot)
        valid,made,_,draw=_features(board)
        ids=np.array([INDEX[frozenset(p)] for p in right])
        dist=abs(made[:,None]-made[ids])+abs(draw[:,None]-draw[ids])
        nearest=dist.argmin(axis=1)
        nearest[ids]=np.arange(len(ids))
        projection=np.asarray(result['call_policy'])[nearest]
        mapping={t:projection[:,i] for i,t in enumerate(prices)}
        return mapping,dict(status='restricted_projection',gap_bb=result['gap_bb'],
                            street_spr_calibration=prior,
                            sizes=prices,representatives=len(left),
                            assumptions='Unraised HU in position. First defense conditional on no raise. Range quantiles, no fees in subgame.')
    except (ValueError,ArithmeticError) as exc:
        # The lightweight fit failed development gates. Retain only legacy estimates.
        return {},dict(status='unresolved_legacy_only',reason=str(exc))


def continuation(mapping,hand,cost,roll,aggression):
    # Preserve the raise subgame. Calibrate only the remaining fold vs call.
    if roll<aggression:
        return 'RAISE'
    rate=mapping[cost][INDEX[frozenset(hand)]]
    return 'CALL' if roll<aggression+(1-aggression)*rate else 'FOLD'


if __name__=='__main__':
    from pathlib import Path
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('file',type=Path)
    parser.add_argument('--deep',action='store_true')
    args=parser.parse_args()
    print(json.dumps(analyze_game(json.loads(args.file.read_bytes()),deep=args.deep),
                     ensure_ascii=False,allow_nan=False,indent=2))
