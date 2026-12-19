"""Sample remaining postflop streets using only the acting seat's information."""
from .response55 import choose
from . import match105
from .effective75 import contestable
from . import postprior70
from .river75 import safe_call, _safe_showdown


def continue_streets(active, final, *, order, capacity, positions, board, shown,
                     holes, ante, bb, rolls, play, max_raises=3, no_invest=None,
                     squid_holders=None, unified_response=False):
    """Return eligible seats, cumulative wagers, street events, cap count, refunds.

    capacity is stack plus wagers after antes. order starts left of the button.
    Supply common uniforms by street and restart their cursors for each candidate.
    """
    if (shown not in (3,4,5) and not (unified_response and shown==0)) or len(board)!=5:
        raise ValueError("Expected postflop state and five-card runout")
    trace=[]
    capped=refunds=0
    for k in range(max(3,shown+1),6):
        if len(active)<2:
            break
        remaining={s:capacity[s]-final[s] for s in order}
        if min(remaining.values())<0:
            raise ArithmeticError("Negative remaining stack")
        pending={s for s in active if remaining[s]}
        if len(pending)<2:
            break
        state=dict(active=active,order=order,pending=pending,remaining=remaining,
                   acted={},committed=dict.fromkeys(order,0),high=0,last_full=bb,
                   callers=0,raises=0,facing=None)
        public=tuple(board[:k])
        stream=iter(rolls[k])

        def decide(s,due,call,minimum,players,callers,raises,facing,total,stacks,*,context,active_seats):
            waiting,funded,commits,wagers,_=context
            last=len(waiting)==1  # betting_round keeps only funded players pending
            roll=next(stream)
            if s==no_invest:
                return ('FOLD',0) if due else ('CHECK',call)
            stack, option = stacks[s], minimum
            if unified_response:
                stack, option = match105.depth(s,active_seats,commits,stacks,due,minimum)
            if unified_response and due:
                # Only layers reached after calling are in this price. Wagers
                # include prior streets and folded contributions, not antes.
                # betting_round separately caps the latest increase and the
                # pot before that increase for this particular responder.
                pot=ante+contestable(wagers,wagers[s]+due)
                price=(facing[0],max(bb,facing[1]+ante),facing[2]) if facing else None
                (fold,match,aggression),target=postprior70.prior(public,holes[s],
                    position=positions.get(s),due=due,call=call,minimum=option,
                    active=players,callers=callers,raises=raises,facing=price,total=pot,
                    stack=stack,last=last,bb=bb,defer_river_guard=True)
                # Preserve the rollout's common uniforms across versions.
                # response55.choose samples aggression, then call, then fold.
                if option is not None and roll<aggression:
                    target=max(target,minimum)
                    action=('ALL_IN' if target==call+stacks[s]-due else 'RAISE',target)
                elif roll-aggression<match or not fold:
                    action=('CALL',call)
                else:
                    action=('FOLD',0)
            else:
                price=(facing[0],facing[1]+ante,facing[2]) if facing else None
                action=choose(public,holes[s],positions.get(s),due,call,option,players,
                              callers,raises,price,ante+total,stack,last,roll,bb)
                if unified_response and stack < stacks[s]:
                    action=match105.opening_move(action,minimum,call+stacks[s])
            # Reassigning only sampled folds preserves the legal raise mass.
            if (action[0]=='FOLD' and k==5
                    and safe_call(public, holes[s], s, due, wagers, active_seats, ante, bb,
                                  order, last, future=True, squid_holders=squid_holders)):
                return 'CALL',call
            return action

        live,amounts,events,cut,refund=play(state,final,None,decide,
                                            max_raises=max_raises,contextual=True,include_active=True)
        paid={}
        for s,kind,target in events:
            if kind!='FOLD':
                paid[s]=target
        if (not live or not live<=active or refund<0 or
                sum(amounts.values())+refund!=sum(final.values())+sum(paid.values()) or
                any(not final[s]<=amounts[s]<=capacity[s] for s in order)):
            raise ArithmeticError("Street accounting mismatch")
        active,final=live,amounts
        trace.append((k,events))
        capped+=cut
        refunds+=refund
    return active,final,trace,capped,refunds
