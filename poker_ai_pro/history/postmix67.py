"""Conditional postflop historical response layers. No inference from outcomes."""
from .raise_responses import response_levels, response_mix
from .response_models import training_allowed


def mixes(rows, *, street, kind, active, position, prior, size, depth, player, calibrated=False):
    """Use only observed peer decisions for this betting street and price context."""
    if street not in ('flop','turn','river') or kind not in ('first','reraise'):
        raise ValueError('Expected a postflop price decision')
    if calibrated:
        from .calibration77 import fit
        return fit(rows, street=street, kind=kind, active=active, position=position,
                   prior=prior, size=size, depth=depth, player=player)
    # The scanner yields canonical hands. Ignore conflicting copies of a decision.
    unique={}
    for row in rows:
        if row['street']!=street or not training_allowed(row):
            continue
        event=(row['hand_id'],row['seq'])
        if event in unique and row!=unique[event]:
            unique[event]=None
        else:
            unique[event]=row
    same=[r for r in unique.values() if r and r['action'] in ('fold','call','raise')]
    group,individual,details=response_levels(same,kind=kind,active=active,position=position,
                                             prior=prior,size=size,depth=depth,player=player)
    g,p=(response_mix(sample,cap=.25) for sample in (group,individual))
    audit={k:details[k] for k in ('chosen_group','chosen_personal','group','personal')}
    audit.update(street=street,kind=kind,position=position,active=active,prior_call=prior,
                 size=size,depth=depth,identity_confirmed=player is not None,
                 group_hands=len({x['hand_id'] for x in group}),
                 personal_hands=len({x['hand_id'] for x in individual}),
                 group_weight=g[0],personal_weight=p[0],net_group_weight=g[0]*(1-p[0]),
                 prior_weight=(1-g[0])*(1-p[0]))
    return g,p,audit
