"""Conditional response rollout. Geometric heads-up sizing is a planning
reference only; the multiway simulator settles the actual resulting layers.
"""
from collections import Counter

from .g54.poker_math.cards import RANKS, validate_cards
from .future72 import continue_streets as _later
from .response55 import choose


def postflop_plan(board, *, pot, high, due, effective, active, position, lo, hi, step=1):
    """Legal street targets, including the call before any raise increment.

    effective is the integer contestable stack remaining after a call.
    Fractions are candidate sizes, not action probabilities.
    """
    board=validate_cards(board)
    if (len(board) not in (3,4,5) or
        any(type(x) is not int for x in (pot,high,due,effective,active,lo,hi,step))
        or not 2<=active<=9 or not 0<=due<=high<lo<=hi
        or pot<=0 or step<=0 or effective<0):
        raise ValueError("Invalid postflop sizing context")
    ranks={RANKS.index(c[0])+2 for c in board}
    paired=len(ranks)<len(board)
    if 14 in ranks:
        ranks.add(1)
    connected=max(sum(i in ranks for i in range(s,s+5)) for s in range(1,11))>=3
    suited=max(Counter(c[1] for c in board).values())
    flush=suited>=3
    wet=connected or flush or (len(board)<5 and suited==2)
    late=position in ('IP','BTN','BTN / SB','BTN/SB','CO')
    price=pot+due
    spr=effective/price
    streets=6-len(board)
    geo=((1+2*spr)**(1/streets)-1)/2
    # Small probe, ordinary value/protection, stack-planning size. Never
    # infer a frequency from the number of distinct sizes after snapping.
    small=.25 if paired and not wet else .33 if late else .4
    value=.80 if wet else .60
    if active>2:
        small=max(.40,small)
        value+=.10
    if due:
        small=max(small,.5)
    polar=1.5 if active==2 and late else 1.
    fractions=sorted({small,value,min(geo,polar)})
    cap=max(lo,min(hi,high+effective))
    highest=lo+((cap-lo)//step)*step
    targets=set()
    for f in fractions:
        raw=high+price*f
        snapped=lo+round((raw-lo)/step)*step
        targets.add(max(lo,min(highest,snapped)))
    return dict(targets=sorted(targets),spr=spr,geometric=geo,fractions=fractions,
                active=active,position=position,texture=dict(paired=paired,
                    connected=connected,max_suit=suited,wet=wet))


def continue_streets(active, final, *, order, capacity, positions, board, shown,
                     holes, ante, bb, rolls, play, max_raises=3, no_invest=None,
                     squid_holders=None, unified_response=False):
    """Extend future72 with one flop betting round after preflop.

    The board has already been dealt for this draw. Only reveal its first
    three cards to the flop policy. The caller owns all per-street rolls.
    """
    if len(board)!=5 or shown not in (0,3,4,5):
        raise ValueError("Expected a five-card runout and valid prefix length")
    # The training path uses a single betting-round loop for all three
    # postflop streets. Retain the historical flop policy for legacy callers.
    if shown or unified_response:
        return _later(active,final,order=order,capacity=capacity,positions=positions,
                      board=board,shown=shown,holes=holes,ante=ante,bb=bb,
                      rolls=rolls,play=play,max_raises=max_raises,no_invest=no_invest,
                      squid_holders=squid_holders,unified_response=unified_response)
    if len(active)<2:
        return active,final,[],0,0
    remaining={s:capacity[s]-final[s] for s in order}
    if min(remaining.values())<0:
        raise ArithmeticError("Negative remaining stack")
    pending={s for s in active if remaining[s]}
    if len(pending)<2:
        return active,final,[],0,0
    state=dict(active=active,order=order,pending=pending,remaining=remaining,
               acted={},committed=dict.fromkeys(order,0),high=0,last_full=bb,
               callers=0,raises=0,facing=None)
    public=tuple(board[:3])
    stream=iter(rolls[3])

    def decide(s,due,call,minimum,players,callers,raises,facing,total,stacks,*,context):
        roll=next(stream)
        if s==no_invest:
            return ('FOLD',0) if due else ('CHECK',call)
        waiting,funded,_,_,_=context
        last=not ((waiting & funded)-{s})
        pot=ante+total
        price=(facing[0],facing[1]+ante,facing[2]) if facing else None
        return choose(public,holes[s],positions.get(s),due,call,minimum,players,
                      callers,raises,price,pot,stacks[s],last,roll,bb)
    live,amounts,events,cut,refund=play(state,final,None,decide,
                                        max_raises=max_raises,contextual=True)
    paid={s:target for s,kind,target in events if kind!='FOLD'}
    if (not live or not live<=active or refund<0 or
            sum(amounts.values())+refund!=sum(final.values())+sum(paid.values()) or
            any(not final[s]<=amounts[s]<=capacity[s] for s in order)):
        raise ArithmeticError("Flop accounting mismatch")
    trace=[(3,events)]
    if len(live)<2 or sum(capacity[s]>amounts[s] for s in live)<2:
        return live,amounts,trace,cut,refund
    live,amounts,later,capped,returned=_later(live,amounts,order=order,
        capacity=capacity,positions=positions,board=board,shown=3,holes=holes,
        ante=ante,bb=bb,rolls=rolls,play=play,max_raises=max_raises,no_invest=no_invest,
        squid_holders=squid_holders)
    trace.extend(later)
    return live,amounts,trace,cut+capped,refund+returned
