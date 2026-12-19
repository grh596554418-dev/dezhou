"""Replay all verified observations and cross-check postflop contexts from the public prefix."""
from collections import Counter
from pathlib import Path
import sys,json
from windows75 import (iter_corrected, verify, bind_input, TableState, as_route, positions_by_seat, digest)
from verify77 import frames


def run(root):
    from poker_ai_pro.ranges78 import postflop_contexts
    valid=Counter()
    seen={}
    n=Counter()
    clipped=0
    bad=[]
    for l,i,record in iter_corrected(root):
        x=record['input_snapshot']
        before=digest(x)
        try:
            verify(x)
        except ValueError as err:
            assert (l,i)==('b',4931) and 'pending actor' in str(err)
            bad.append([l,i])
            continue
        s=x['state'].copy()
        valid[s['street']]+=1
        if s['street']=='preflop':
            continue
        for key in ('visible_cards','hero_cards','seats','stacks','contributions','squid_owners'):
            if s.get(key) is not None:
                s[key]=tuple(s[key])
        rep=x['replay']
        b=bind_input(TableState(**s),rep)
        route=as_route(rep['panel_route'],s['street'],rep['frame'])
        order=rep['legal_rule_profile']['clockwise_dealt_seats']
        positions=positions_by_seat(s['dealer'],order,ring=order,heads_up_button='SB')
        d=postflop_contexts(b,route,positions)
        active=set(order)
        street=''
        earlier=[]
        for j,a in enumerate(route):
            if a.street!=street:
                street=a.street
                high=raises=callers=0
                paid=Counter()
            if a.street!='preflop' and a.kind!='fold':
                ctx=d[j]
                assert ctx['active']==len(active) and a.seat in active
                assert ctx['position']==positions[a.seat]
                assert ctx['raises']==raises and ctx['callers']==callers
                assert ctx['due']==min(high-paid[a.seat],ctx['stack'])
                if a.pot_before is not None:
                    assert 0<ctx['total']<=a.pot_before
                    clipped+=ctx['total']<a.pot_before
                n[street+'_'+a.kind]+=1
                key=digest([l,s['hand_id'],earlier,street,a.seat,a.kind])
                assert seen.setdefault(key,digest(ctx))==digest(ctx),(l,i,j)
                if a.kind in ('bet','raise'):
                    raises+=1
                    callers=0
                    high=a.amount
                elif a.kind=='call':
                    callers+=1
                paid[a.seat]+=a.amount or 0
            if a.kind=='fold':
                active.remove(a.seat)
            earlier.append([a.seat,a.street,a.kind,a.amount])
        assert before==digest(x)
    assert sum(valid.values())==407 and bad==[['b',4931]]
    return dict(valid=valid,rejected=bad,postflop_events_including_repeats=n,
                distinct_prefixes=len(seen),clipped=clipped,frames=frames(root))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    result=run(Path(sys.argv[1]))
    print(result)
    Path(sys.argv[2]).write_text(json.dumps(result,indent=1),encoding='utf8')
