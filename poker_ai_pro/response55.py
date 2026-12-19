"""Sequential offline response prior. These are heuristic probabilities.

The caller supplies the current prefix, including live pot and prior callers
since the last increase. The last flag means closing action, not button.
The caller enforces reopening and effective price via minimum and total.
Only the acting hand and public cards enter the score. A lone ace in a
three-flush suit is a blocker proxy, not a complete count of blocked nuts.
"""
from functools import lru_cache
from math import exp, log1p
from .g54.poker_math.cards import RANKS, validate_cards
from .g54.poker_math.hand_masks import CARD_PARTS, _rank, _parts
from .pf_ranges import strength


_RUNS = tuple(31 << i for i in range(10))
_BITS = {c:(1 << (i+1)) | (c=="A") for i,c in enumerate(RANKS)}


@lru_cache(4096)
def _texture(board):
    parts = _parts(board)
    bits = parts[0]
    public = (bits << 1) | (bits >> 12)
    return (public,bits.bit_length()+1,bool(parts[1]),parts,
            _rank(*parts) if len(board)==5 else None)


@lru_cache(32768)
def _post(board, hand):
    # probabilities() has already validated all cards together. _parts
    # copies the board's suit masks before adding the two private cards.
    public,top,paired,parts,board_rank = _texture(board)
    full = _parts(hand,*parts)
    rank = _rank(*full)
    a,b = hand
    hole = _BITS[a[0]] | _BITS[b[0]]
    value = (.11,.38,.70,.79,.86,.90,.96,.99,1.)[rank[0]]
    if not rank[0]:
        value += .05*(hole >> top).bit_count()
    if rank[0] == 1:
        if not hole & (1 << (rank[1]-1)):
            value = .21
        elif rank[1]>=top:
            value = .60
    if rank[0] in (2,3) and paired:
        value -= .10
    if len(board)==5 and rank==board_rank:
        value = .19
    sa,sb = CARD_PARTS[a][1],CARD_PARTS[b][1]
    blocker = ((a[0]=='A' and parts[4][sa].bit_count()==3)
               or (b[0]=='A' and parts[4][sb].bit_count()==3))
    draw = 0.
    if len(board)<5 and rank[0]<5:
        flush = full[4][sa].bit_count()==4 or full[4][sb].bit_count()==4
        missing = ~(hole | public)
        private = hole & ~public
        outs = 0
        if rank[0]<4:
            for run in _RUNS:
                if run & private and (run & missing).bit_count()==1:
                    outs |= run & missing
        draw = (.19*flush+.08*min(2,outs.bit_count()))*(1 if len(board)==3 else .66)
    return min(1.,value+draw),draw,blocker


@lru_cache(32768,typed=True)
def _valid_cards(*cards):
    if len(set(cards)) != len(cards) or any(type(c) is not str or c not in CARD_PARTS for c in cards):
        validate_cards(cards)


@lru_cache(8192)
def _preflop(hand,depth):
    return strength(hand,depth),0.,hand[0][0]=='A' or hand[1][0]=='A'


def probabilities(board,hand,position,due,call,minimum,players,callers,raises,
                  facing,total,stack,last,bb=6,*,terminal172=False):
    """Map legal (action, street target) to mass. CALL can exhaust a stack."""
    board,hand=tuple(board),tuple(hand)
    if (len(board) not in (0,3,4,5) or len(hand)!=2 or not 2<=players<=9
            or min(due,call,callers,raises)<0 or min(total,stack,bb)<=0):
        raise ValueError('Invalid response context')
    cards=board+hand
    try:
        _valid_cards(*cards)
    except TypeError:
        # Let the validator handle malformed non-hashable card objects.
        validate_cards(cards)
    cost=min(due,stack)
    if call<cost:
        raise ValueError('Target below incremental call')
    ceiling=int(call+stack-cost)
    if minimum is not None and not call<minimum<=ceiling:
        raise ValueError('Illegal increase limits')
    passive=('CALL' if due else 'CHECK',int(call))
    if not due and minimum is None:
        return {passive:1.}
    if board:
        score,draw,blocker=_post(board,hand)
    else:
        score,draw,blocker=_preflop(hand,ceiling/bb)
    # All hand and board dependencies enter through these exact features.
    # Keep the cached mapping private, as callers may mutate the result.
    return _distribution(bool(board),score,draw,blocker,
                         not board and hand[0][0]==hand[1][0]=='A',
                         position,due,call,minimum,players,callers,raises,
                         (facing[0],facing[1]) if facing else None,total,
                         stack,last,bb,cost,ceiling,passive,terminal172).copy()


_LATE248={'BTN':.045,'CO':.028,'HJ':.012,'UTG':-.035,'SB':-.015}


@lru_cache(8192)
def _attack248(score,draw,blocker,late,crowd,callers,raises,last,squeeze,facing_price):
    """The conditional aggression rate does not depend on target stack or pot size."""
    value=1./(1.+exp((.735+.027*min(raises,4)-score-late)/.061))
    bluff=(.055+.08*blocker+.24*draw+.025*last)/(1+.45*crowd+.35*callers+.8*raises)
    if squeeze:
        bluff+=.025*(1+blocker)/(1+crowd)
    if not facing_price:
        bluff+=.12/(1+crowd)
    return value*(.74 if facing_price else .87)+(1.-value)*bluff


@lru_cache(16384)
def _distribution(board,score,draw,blocker,aces,position,due,call,minimum,
                  players,callers,raises,facing,total,stack,last,bb,cost,ceiling,passive,terminal172):
    # Prior callers improve direct odds through total. Allow speculative
    # overcalls, but reduce bluffs through an increasingly crowded field.
    crowd=players-2
    late=_LATE248.get(position,0.)
    close=.035 if last else -.018
    price=cost/(total+cost)
    pressure=cost/stack
    if terminal172:
        if not (board and cost == stack and minimum is None):
            raise ValueError("Expected an effective postflop all-in with no legal raise")
        # At the effective cap, cost/stack is identically one. The portion
        # of the final contestable pot made up of the two matched payments
        # varies from zero to one, even when an overbet is refunded.
        pressure=min(1.,2*price)
    latest=min(2.,facing[0]/max(bb,facing[1])) if facing else 0.
    entry=.21+.65*price+.16*pressure+.016*crowd+.023*min(raises,5)+.025*latest
    if not board:
        entry+=.065*log1p(cost/bb)
    entry-=late+close+min(callers,3)*(.022 if not board else .009)
    defend=1./(1.+exp((min(.84,entry)-score)/.082)) if due else 1.
    if aces:
        defend=1.
    result={}
    aggression=0.
    if minimum is not None:
        # Isolate with value or squeeze selectively after an open and calls.
        squeeze=bool(not board and callers and raises==1)
        rate=_attack248(score,draw,blocker,late,crowd,callers,raises,last,squeeze,bool(due))
        aggression=defend*rate
        fraction=.75 if score>.70 or squeeze else .5
        target=max(int(minimum),int(call)+round(fraction*(total+cost)))
        if target>=ceiling or ceiling-target<=.2*(total+cost):
            result['ALL_IN',ceiling]=aggression
        else:
            result['RAISE' if call else 'BET',target]=aggression
    result[passive]=defend-aggression
    if defend<1.:
        result['FOLD',0]=1.-defend
    return result


def choose(board,hand,position,due,call,minimum,players,callers,raises,
           facing,total,stack,last,roll,bb=6):
    if not 0<=roll<1:
        raise ValueError('Expected a uniform draw in [0,1)')
    # Unopened postflop nodes only have bet/check mass. Keep the same draw,
    # order and threshold, deferring target arithmetic until a bet is sampled.
    if (due==call==callers==raises==0 and not facing and type(board) is tuple
            and type(hand) is tuple and len(board) in (3,4,5) and len(hand)==2
            and 2<=players<=9 and total>0 and type(stack) is int and stack>0 and bb>0
            and type(minimum) is int and 0<minimum<=stack):
        try:
            _valid_cards(*board,*hand)
        except TypeError:
            validate_cards(board+hand)
        score,draw,blocker=_post(board,hand)
        if roll>=_attack248(score,draw,blocker,_LATE248.get(position,0.),players-2,0,0,last,False,False):
            return "CHECK",0
        target=max(minimum,round((.75 if score>.70 else .5)*total))
        if target>=stack or stack-target<=.2*total:
            return "ALL_IN",stack
        return "BET",target
    dist=probabilities(board,hand,position,due,call,minimum,players,callers,
                       raises,facing,total,stack,last,bb)
    for action,p in dist.items():
        roll-=p
        if roll<0:
            return action
    return action
