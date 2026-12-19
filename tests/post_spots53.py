from tests.pf_spots import spot

def post(street='flop',n=2,raised=False,facing=False,deep=100,lead=None):
    hero=1 if facing and n==2 else (3 if facing else 2)
    order=[1,2] if n==2 else [*range(4,n+1),1,2,3]
    r=spot('post',n,hero,depth=deep)
    s=r['input_snapshot']['state']
    rep=r['input_snapshot']['replay']
    s.update(hero_cards=['Ah','Qh'],street=street,visible_cards=['Jh','8h','2d','Tc','3c'][:{'flop':3,'turn':4,'river':5}[street]])
    def add(seat,kind,delta=None):
        idx=len(rep['actions'])+1
        action=dict(seat=seat,street=current)
        if delta:
            s['stacks'][seat-1]-=delta
            s['contributions'][seat-1]+=delta
            s['pot']+=delta
            action['amount']=delta
        rep['panel_route'].append(dict(action,kind=kind,sequence=idx,pot_before=s['pot']-(delta or 0),evidence=f'{idx}:{idx}:synthetic'))
        rep['actions'].append(dict(action,kind='wager',semantics='incremental') if delta else dict(action,kind=kind))
        rep['event_ids'].append(str(idx))
        rep['frame']=idx+1
    current='preflop'
    target=18 if raised else 6
    for i,j in enumerate(order):
        delta=target-s['contributions'][j-1]
        add(j,'raise' if not i and raised else 'call' if delta else 'check',delta or None)
    for current in ('flop','turn','river'):
        s['contributions']=[0]*9
        if current==street:
            if facing:
                add(2,'bet',12)
            break
        for j in [*range(2,n+1),1]:
            if current==lead:
                add(j,'bet' if j==2 else 'call',12)
            else:
                add(j,'check')
    return r
