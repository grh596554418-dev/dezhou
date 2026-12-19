"""Independent river path enumerator vs sequential rollout, same response prior.
No unknown future cards, no conflicting holes, common starting stacks.
"""
import json
from unittest.mock import patch
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from random import Random
import numpy as np
from poker_ai_pro.response55 import probabilities
from poker_ai_pro import multi55
from poker_ai_pro.pf_ranges import COMBOS
from poker_ai_pro.g54.poker_math.cards import DECK,reference_rank
from tests.spots55 import table


def audit(n):
    r=table(n,'river')
    b,p,moves,weights,report,hu,projection,antes,wagers=multi55._state(r)
    board=tuple(b.state.visible_cards)
    deck=[x for x in DECK if x not in board+b.state.hero_cards]
    Random(450+n).shuffle(deck)
    actors=list(range(3,n+1))+[1]
    hands={2:b.state.hero_cards}
    for s in actors:
        pair=deck.pop(),deck.pop()
        hands[s]=pair
        weights[s]=np.array([float(set(h)==set(pair)) for h in COMBOS])
    rank={s:reference_rank(board+h) for s,h in hands.items()}
    button=1
    start=21*n
    seats=[2,*actors]
    pos=dict(zip(seats,('SB','BB',*{3:(),4:('UTG',),5:('UTG','CO'),6:('UTG','HJ','CO'),
        7:('UTG','LJ','HJ','CO'),8:('UTG','UTG+1','LJ','HJ','CO'),
        9:('UTG','UTG+1','UTG+2','LJ','HJ','CO')}[n],'BTN'),strict=True))
    sums=np.zeros(4)
    leaves=0

    def walk(queue,alive,paid,price,raised,prior,facing,mass,initial_calls):
        nonlocal leaves
        if not queue or len(alive)==1:
            leaves+=1
            contributions=dict(paid)
            top,second=sorted(contributions.values(),reverse=True)[:2]
            if top!=second:
                contributions[max(contributions,key=contributions.get)]=second
            pot=start+sum(contributions.values())
            pot-=min(18,pot*3//100)
            best=max(rank[s] for s in alive)
            winners=[s for s in seats if s in alive and rank[s]==best]
            hero=-contributions[2]
            if 2 in winners:
                hero+=pot//len(winners)+int(winners.index(2)<pot%len(winners))
            sums[:]+=mass*np.array([1,hero,initial_calls>=2,raised],float)
            return
        s=queue[0]
        options=probabilities(board,hands[s],pos[s],price-paid[s],price,None if raised else 12,
            len(alive),prior,1+int(raised),facing,start+sum(paid.values()),579-paid[s],len(queue)==1)
        for (kind,target),prob in options.items():
            q=queue[1:]
            left=alive.copy()
            next_paid=paid.copy()
            if kind=='FOLD':
                left.remove(s)
            else:
                next_paid[s]=target
            if target>price:
                assert not raised and kind=='RAISE'
                j=seats.index(s)
                queue2=[a for a in (seats[j+1:]+seats[:j]) if a in left]
                walk(queue2,left,next_paid,target,True,0,(target-price,18*n+sum(paid.values()),s),mass*prob,initial_calls)
            else:
                called=kind=='CALL'
                walk(q,left,next_paid,price,raised,prior+called,facing,mass*prob,initial_calls+(called and not raised))
    walk(actors,set(seats),{s:6 if s==2 else 0 for s in seats},6,False,0,(6,18*n,2),1.,0)
    assert abs(sums[0]-1)<1e-9
    with patch.object(multi55,'_state',return_value=(b,p,moves,weights,report,hu,projection,antes,wagers)):
        trial=multi55.run(r,samples=12000,focus=('BET',6),max_raises=2)['actions'][0]
    delta=abs(trial['chip_ev']-sums[1])
    err=max(abs(trial['multiple_call_rate']-sums[2]),abs(trial['reraise_rate']-sums[3]))
    assert err<=.02 and delta<=4*trial['standard_error']+.001,(n,sums,trial)
    return n,dict(leaves=leaves,exact_ev=sums[1],simulated_ev=trial['chip_ev'],se=trial['standard_error'],
        exact_multiple=sums[2],simulated_multiple=trial['multiple_call_rate'],exact_raise=sums[3],
        simulated_raise=trial['reraise_rate'],max_probability_error=err)

if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=5) as pool:
        out=dict(pool.map(audit,range(3,10)))
    print(out[3],max(x['max_probability_error'] for x in out.values()))
    Path('poker_ai_pro_reports/tree55.json').write_text(json.dumps(out,indent=2),encoding='utf8')
