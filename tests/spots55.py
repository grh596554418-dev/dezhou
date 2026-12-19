"""Deterministic synthetic snapshots. Seat numbers increase clockwise from BTN 1."""
from tests.pf_spots import spot


def _build(name,n,hero,street,lines,starts=None):
    r=spot(name,n,hero,overrides=starts)
    s=r['input_snapshot']['state']
    rep=r['input_snapshot']['replay']
    s.update(street=street,hero_cards=['Ah','Qh'],
             visible_cards=['Jh','8h','2d','Tc','3c'][:dict(preflop=0,flop=3,turn=4,river=5)[street]])
    for current in ('preflop','flop','turn','river'):
        if current!='preflop':
            s['contributions']=[0]*9
        for seat,target in lines.get(current,()):
            idx=len(rep['actions'])+1
            before=s['pot']
            high=max(s['contributions'])
            delta=0 if target is None else target-s['contributions'][seat-1]
            action=dict(seat=seat,street=current)
            if delta:
                assert 0<delta<=s['stacks'][seat-1]
                s['contributions'][seat-1]=target
                s['stacks'][seat-1]-=delta
                s['pot']+=delta
                action['amount']=delta
                kind='call' if target<=high else ('raise' if high else 'bet')
                rep['actions'].append(dict(action,kind='wager',semantics='incremental'))
            else:
                kind='fold' if target is None else 'check'
                rep['actions'].append(dict(action,kind=kind))
            rep['panel_route'].append(dict(action,kind=kind,sequence=idx,pot_before=before,
                                           evidence=f'{idx}:{idx}:synthetic'))
            rep['event_ids'].append(f'{name}-{idx}')
            rep['frame']=idx+1
        if current==street:
            break
    return r


def table(n,street):
    if type(n)!=int or not 2<=n<=9:
        raise ValueError('Expected 2 to 9 players')
    order=[1,2] if n==2 else [*range(4,n+1),1,2,3]
    lines={}
    if street!='preflop':
        lines['preflop']=[(s,18) for s in order]
    for previous in ('flop','turn','river'):
        if street in ('preflop',previous):
            break
        lines[previous]=[(s,0) for s in [*range(2,n+1),1]]
    return _build(f'{street}_{n}',n,order[0] if street=='preflop' else 2,street,lines)


def spots():
    for n in range(2,10):
        for street in ('preflop','flop','turn','river'):
            yield f'{street}_{n}',table(n,street)
    yield 'facing_open',_build('facing_open',6,5,'preflop',dict(preflop=[(4,60)]))
    yield 'facing_multiple_calls',_build('facing_multiple_calls',6,1,'preflop',
                                         dict(preflop=[(4,60),(5,60),(6,60)]))
    yield 'river_sidepots',_build('river_sidepots',5,1,'river',
        dict(preflop=[(4,18),(5,48),(1,48),(2,48),(3,None)],flop=[(2,24),(1,24)],
             turn=[(2,0),(1,0)],river=[(2,60)]),{4:21,5:51,2:225})
    yield 'to_heads_up',_build('to_heads_up',4,1,'turn',
        dict(preflop=[(4,18),(1,18),(2,18),(3,18)],flop=[(2,36),(3,None),(4,None),(1,36)],
             turn=[(2,0)]))
    r=_build('classic_squid',9,3,'river',dict(
        preflop=[(s,18) for s in [4,5,6,7,8,9,1,2,3]],
        flop=[(s,0) for s in [2,3,4,5,6,7,8,9,1]],
        turn=[(s,0) for s in [2,3,4,5,6,7,8,9,1]],river=[(2,60)]))
    r['input_snapshot']['state'].update(
        squid_remaining=1,squid_owners=['present']*2+['absent']*2+['present']*5)
    r['input_snapshot']['replay']['game']='classic-squid'
    yield 'classic_squid',r
