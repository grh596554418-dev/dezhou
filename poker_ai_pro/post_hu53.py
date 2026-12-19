"""No-rake HU comparison, separate from full continuation EV."""
from functools import lru_cache
import numpy as np
from .pf_ranges import COMBOS
from .post_ref53 import solve, _deals
from .post_range53 import _features


def representatives(board,weights,count=16):
    """Systematic quantiles over current strength, retaining blockers in each matchup."""
    valid,made,_,draw=_features(board)
    order=np.argsort(made+draw,kind='stable')
    cum=np.cumsum(weights[order]*valid[order])
    indexes=order[np.searchsorted(cum,cum[-1]*(np.arange(count)+.5)/count)]
    if len(set(indexes))<count:
        # Repeated quantiles imply concentrated posterior. Never duplicate private hands.
        raise ValueError('Posterior too concentrated for equal-mass representatives')
    return tuple(COMBOS[i] for i in indexes)


@lru_cache(64)
def _solve(board,left,right,pot,bets,cap):
    return solve(dict(board=board,hero=left,villain=right,pot_bb=pot,bets_bb=list(bets),
                      effective_bb=cap),tolerance=.005)


def restricted(board,left,right,pot,bets,cap):
    result=_solve(tuple(board),tuple(map(tuple,left)),tuple(map(tuple,right)),pot,tuple(bets),cap)
    return dict(value_bb=result['value_bb'],gap_bb=result['gap_bb'],
                action_ev_bb=result['hero_action_ev_bb'],call_policy=result['call_policy'])


def compare(bound,initial,weights,choices):
    h=bound.hero_seat
    st=bound.state
    if len(weights)!=2 or initial['high'] or len(bound.ledger.dealt)!=2 and any(
            v==0 and s in initial['active'] for s,v in initial['remaining'].items()):
        return dict(status='outside_tree')
    v=next(s for s in weights if s!=h)
    bb=bound.ledger.big_blind
    cap=min(initial['remaining'][h],initial['remaining'][v])/bb
    pot=st.pot/bb
    bets=sorted({x/bb for k,x in choices if k in ('BET','ALL_IN') and x/bb<=cap})
    if not bets:
        return dict(status='outside_tree')
    board=st.visible_cards
    try:
        left=representatives(board,weights[h])
        right=representatives(board,weights[v])
        result=restricted(board,left,right,pot,bets,cap)
        # Evaluate the actual hand after solving. Do not alter either input range.
        allowed=[i for i,p in enumerate(right) if not set(st.hero_cards).intersection(p)]
        eq,_=_deals(dict(hero=[st.hero_cards],villain=[right[i] for i in allowed],board=board))
        y=np.asarray(result['call_policy'])[allowed]
        values=[float(pot*eq.mean())]+[
            float(np.mean(pot+y[:,j]*((pot+2*b)*eq[0]-b-pot))) for j,b in enumerate(bets)]
        return dict(status='restricted',value_bb=result['value_bb'],gap_bb=result['gap_bb'],
                    checkdown_ev_bb=values[0],bet_ev_bb=list(zip(bets,values[1:])),
                    range_size=len(left),compatible_villains=len(allowed),
                    scope='16 quantiles each, no rake or squid, check ends betting, no raises or later wagers')
    except (ArithmeticError,ValueError) as exc:
        return dict(status='unknown',reason=str(exc))
