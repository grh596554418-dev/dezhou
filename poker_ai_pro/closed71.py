"""Exhaustive river call/fold comparison conditional on one opponent range."""
from math import fsum
from .g54.poker_math.hand_masks import mask_rank
from .g54.poker_math.settlement import layer_pots, take_rake, payout
from .g54.poker_math.squid_round import round_value

def closed_river(choices, initial, wagers, antes, hero, state, ordered, combos, cdf,
                 opponent, rules, bb, classic, squid, holders, play, *, call_geometry=None):
    high=initial["high"]
    calls=[a for a in choices if a[0]=="CALL"]
    if (len(calls)!=1 or ("FOLD",0) not in choices or
        any(k not in ("FOLD","CALL","ALL_IN") or (k!="FOLD" and t!=calls[0][1])
            for k,t in choices) or calls[0][1]>high or high<=initial["committed"][hero]):
        return None
    def closed(*_):
        raise ValueError("Unexpected action after river closure")
    moves=[("FOLD",0),calls[0]]
    paths={}
    for move in moves:
        active,final,route,_,refund=play(initial,wagers,move,closed)
        pots=layer_pots(antes,final,active,merge=True)
        _,fees=take_rake(pots,state.visible_cards,rules,[],big_blind=bb)
        paths[move]=(pots,fees,final[hero]-wagers[hero],route,refund)
    if call_geometry is not None:
        from .call107 import capture
        pots,fees,cost,_,refund=paths[moves[1]]
        call_geometry.update(capture(hero,pots,fees,cost,refund))
    h=mask_rank((*state.visible_cards,*state.hero_cards))
    masses={1:[],0:[],-1:[]}
    prev=0.
    for hand,cur in zip(combos,cdf,strict=True):
        v=mask_rank((*state.visible_cards,*hand))
        masses[(h>v)-(h<v)].append(cur-prev)
        prev=cur
    probs={k:fsum(v)/prev for k,v in masses.items()}
    def pay(move,outcome):
        pots,fees,cost,_,_=paths[move]
        ranks={hero:outcome,opponent:0}
        chips=payout(pots,fees,ranks,state.dealer,hero,clockwise_order=ordered)-cost
        from .dynamic_ev165 import Dynamic
        from .g54.poker_math.settlement import pot_winners
        if squid and isinstance(holders, Dynamic):
            bonus = holders.bonus(pot_winners(pots[0],ranks), hero)
        else:
            bonus=round_value(holders,pots[0].eligible,ranks,hero,big_blind=bb) if squid else 0.
        return chips,bonus
    valid=not classic or squid
    rows=[]
    for move in moves:
        delta=[[prob*(a-b) for a,b in zip(pay(move,k),pay(moves[0],k))] for k,prob in probs.items()]
        chips,bonus=map(fsum,zip(*delta))
        rows.append(dict(action=move[0],target=move[1],chip_ev=chips,squid_ev=bonus if valid else None,
            total_ev=chips+bonus if valid else None,trace=dict(refund_chips=paths[move][4]),
            example=paths[move][3],**({'mc95':0.} if valid else {'chip_mc95':0.})))
    return dict(actions=rows,enumerated_combos=len(combos),outcomes=dict(win=probs[1],tie=probs[0],loss=probs[-1]))
