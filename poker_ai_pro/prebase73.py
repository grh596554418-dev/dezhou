"""Database-independent preflop rollout prior and raise-size abstraction.

Heuristic class curves, not a solver or a hero EV ranking. Passive means
check if free, otherwise call to the capped street target (including limps).
"""
from functools import lru_cache
from math import exp
from .pf_ranges import hand_class, strength
from .preprior70 import prior as response
from .response55 import probabilities

MODEL = "prebase73_heuristic"
POSITIONS = ('UTG','UTG+1','UTG+2','LJ','HJ','CO','BTN','SB','BB')
TIGHT = dict(zip(POSITIONS,(.065,.055,.045,.03,.015,-.02,-.065,.005,-.035)))
TIGHT.update({"BTN / SB":-.09,"BTN/SB":-.09})

def route(raises,callers):
    if not raises:
        return "isolate_limpers" if callers else "open"
    if raises==1:
        return "squeeze" if callers else "versus_open"
    return "versus_3bet" if raises==2 else "versus_4bet" if raises==3 else "versus_5bet_plus"


@lru_cache(4096)
def _sizes(position,bb,high,cost,pot,raises,callers,minimum,maximum,step):
    if minimum is None:
        return ()
    if maximum is None or minimum<=high or maximum<minimum or step<1:
        raise ValueError("Invalid legal raise interval")
    # Approximate full-pot or fractional raises to street totals, including
    # dead money and previous callers. Blinds usually play out of position.
    fraction=(.55 if raises==0 else .8 if raises==1 else .6)
    if position in ("SB","BB"):
        fraction+=.12
    if callers:
        fraction+=.06
    def snap(x):
        return minimum+min((maximum-minimum)//step,max(0,round((x-minimum)/step)))*step
    normal=snap(high+fraction*(pot+cost))
    pressure=snap(high+max(1.,fraction+.25)*(pot+cost))
    return tuple(sorted({normal,pressure}))


def matched_stack(seat, active, capacity, paid):
    """Preflop chips still matchable by at least one live opponent.

    Capacity is this street's commitment plus chips behind, excluding antes.
    The highest caller may be a player yet to act or an existing all-in.
    Folded chips stay in the pot but a folded stack cannot match a raise.
    """
    limit = max(capacity[s] for s in active if s != seat)
    return max(0, min(capacity[seat], limit) - paid)


def matching_limits248(capacity):
    """During one preflop rollout, a seat's stack plus its commitment is invariant."""
    by_depth = sorted(capacity, key=capacity.get, reverse=True)
    def available(seat, active, paid):
        for other in by_depth:
            if other!=seat and other in active:
                own, limit = capacity[seat], capacity[other]
                remaining = (own if own < limit else limit) - paid
                return remaining if remaining > 0 else 0
        raise ValueError("No live opponent")
    return available


def _effective(stack, cost, call, minimum, matchable):
    # Only the behavior model sees a capped stack. Actual moves and refunds
    # keep their original legal targets, including a minimum above this cap.
    if matchable is None:
        return stack, minimum
    if type(matchable) is not int or not cost <= matchable <= stack:
        raise ValueError("Effective stack disagrees with call cost")
    if matchable == cost or minimum is None:
        return matchable, None
    return matchable, min(minimum, call + matchable - cost)


def _mass(hand,position,bb,due,call,minimum,active,callers,raises,facing,pot,stack,last,all_in):
    if due:
        kind,(fold,flat,raise_p),_=response(hand,position=position,due=due,call=call,
            minimum=minimum,active=active,callers=callers,raises=raises,facing=facing,
            total=pot,stack=stack,last=last,bb=bb,all_in=all_in)
    else:
        dist=probabilities((),hand,position,0,call,minimum,active,callers,raises,
                           facing,pot,stack,last,bb)
        flat=dist['CHECK',call]
        kind,fold,raise_p="first",0.,1-flat
    if not raises and minimum is not None:
        # In unopened pots prefer raising over limping with premium hands.
        score=strength(hand,(stack+call-min(due,stack))/bb)
        threshold=.59+TIGHT.get(position,0.)+.025*min(callers,3)
        attack=1/(1+exp((threshold-score)/.064))
        raise_p=(1-fold)*attack
        flat=(1-fold)-raise_p
    return kind,(fold,flat,raise_p)


def prior(hand, *, position, due, call, minimum, active, callers, raises,
          facing, total, stack, last, bb, all_in, matchable=None):
    """Drop-in stochastic opponent prior for the existing preflop rollout."""
    if due<=0:
        raise ValueError("Use plan() for free options")
    cost=min(due,stack)
    if minimum is not None and not call < minimum <= call+stack-cost:
        raise ValueError("Illegal increase limits")
    available, option = _effective(stack,cost,call,minimum,matchable)
    kind,mass=_mass(hand,position,bb,due,call,option,active,callers,raises,
                    facing,total,available,last,all_in)
    if option is None:
        return kind,mass,None
    limit=max(minimum, call+available-cost)
    sizes=_sizes(position,bb,call,cost,total,raises,callers,minimum,limit,1)
    target=sizes[0] if sizes else None
    if target and limit-target <= (total+cost)*.2:
        target=limit
    return kind,mass,target


def plan(hand, *, position, bb, high, committed, stack, pot, active,
         raises, callers, minimum, maximum, step=1, last=False,
         facing=None, all_in=False, matchable=None):
    """Class prior and candidate sizes. Legal engine supplies limits."""
    if not (bb>0 and high>=committed>=0 and stack>0 and pot>0 and 2<=active<=9
            and raises>=0 and callers>=0):
        raise ValueError("Invalid preflop state")
    due=high-committed
    cost=min(due,stack)
    cap=committed+stack
    if minimum is not None and (maximum is None or maximum>cap):
        raise ValueError("Raise exceeds stack")
    available, option = _effective(stack,cost,committed+cost,minimum,matchable)
    # The shortest legal full raise can exceed the deepest opponent's cap.
    # Keep that target and let the ledger return the unmatched difference.
    limit = min(maximum,max(minimum,committed+available)) if minimum is not None else maximum
    targets=_sizes(position,bb,high,cost,pot,raises,callers,minimum,limit,step)
    if available:
        kind,mass=_mass(hand,position,bb,due,committed+cost,option,active,callers,raises,
                        facing,pot,available,last,all_in)
    else:
        kind,mass="first",(0.,1.,0.)
    return dict(model=MODEL,route=route(raises,callers),position=position,
                targets=list(targets),depth_bb=cap/bb,call_to=committed+cost,
                matchable=available,effective_depth_bb=(committed+available)/bb,
                price76=dict(regime=kind, cost=cost, contestable=pot,
                             price_fraction=cost/(pot+cost), effective_all_in=all_in,
                             prior_continue=1.-mass[0], calibrated=False),
                mass=dict(zip(("fold","passive","raise"),mass)),**{"class":hand_class(hand)})
