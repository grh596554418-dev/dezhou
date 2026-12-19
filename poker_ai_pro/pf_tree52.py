"""Restricted offline preflop continuation. Policy thresholds are model assumptions.

Prices and raises refer to street totals, never including antes. No response
sees other seats' hidden cards, the board, or the eventual result.
"""
import numpy as np
from .foundation import derive_limits, LegalActionEngine
from .seat_rules import rotate_after


def _realization(live, bets, caps, pot, behind):
    """Fraction of showdown payout retained under modeled postflop pressure.

    Only applies when hero and at least one opponent have money left.
    The fraction falls with SPR and the number of seats yet to act.
    """
    funded = live & (caps[:, None] > bets)
    other = np.where(funded[1:], caps[1:,None]-bets[1:], 0).max(axis=0)
    effective = np.minimum(other, caps[0]-bets[0]) * funded[0]
    pressure = effective/(effective+3*pot)
    out_of_position = (behind[:,None] & funded).sum(axis=0)
    return 1-pressure*(.045+.022*np.maximum(0,live.sum(axis=0)-2)+.023*out_of_position)


def play(bound, move, scores, styles):
    """Hero followed by active opponents in the original ring, independent of button.

    Styles use 0 for tight and 1 for loose. An unset sensitivity bit proves
    changing that style would preserve every decision along this path.
    """
    hero = bound.hero_seat
    profile = bound.provenance['legal_rule_profile']
    ring = profile['clockwise_dealt_seats']
    p = derive_limits(bound,continuation=True)
    seats = [hero]+[s for s in ring if s in p['active'] and s!=hero]
    kind,target = move
    engine = LegalActionEngine()
    menu = engine.generate(bound, derive_limits(bound))
    rule = next((a for a in menu if a['action_type']==kind),None)
    if rule is None:
        raise ValueError('Unverified preflop action')
    engine.validate(rule,target)
    scores = np.asarray(scores,dtype=float)
    n,m = scores.shape
    if m!=len(seats) or not np.all((scores>=0)&(scores<=1)):
        raise ValueError('Expected a score for every active player')
    styles = np.broadcast_to(styles,(n,m-1))
    if not np.all((styles==0)|(styles==1)):
        raise ValueError('Invalid opponent policy')
    bb = bound.ledger.big_blind
    caps = np.array([p['committed'][s]+p['remaining'][s] for s in seats],dtype=np.int64)
    paid = [p['committed'][s] for s in seats]
    pot0 = sum(bound.ledger.balances('ante').values())+sum(p['committed'].values())+target-paid[0]
    paid[0] = target
    live = np.ones((m,n),bool)
    live[0] = kind!='FOLD'
    bets = np.repeat(np.asarray(paid,dtype=np.int64)[:,None],n,axis=1)
    sensitivity = np.zeros((m-1,n),bool)
    raises = np.zeros(n,np.int16)
    order = [seats.index(s) for s in rotate_after(ring,hero) if s in seats]
    post = rotate_after(ring,bound.state.dealer)
    behind = np.array([post.index(s)>post.index(hero) for s in seats])
    h0 = max(target,p['high'])
    last = max(p['last_full'],target-p['high'])
    fixed = sum(bound.ledger.balances('ante').values())
    dead = [v for s,v in p['committed'].items() if s not in seats]
    # Count actual price increases, including short shoves.
    running = bound.ledger.balances('blind')
    peak,prior = bb,0
    for event in bound.ledger.entries:
        if event.kind=='wager':
            running[event.seat] += event.amount
            if running[event.seat]>peak:
                peak = running[event.seat]
                prior += 1
    prior += int(target>p['high'])
    if target==caps[0] and target>=max(caps) and target>p['high']:
        # Nobody can reraise. Reuse the fixed call cost and cap each price
        # at the chips that particular opponent can actually contest.
        left = np.full(n,m,np.int16)
        for i in order[:-1]:
            cost = caps[i]-paid[i]
            if not cost:
                continue
            cap = caps[i]
            visible = fixed + sum(min(cap,v) for v in dead)
            visible += np.minimum(bets,cap).sum(axis=0)
            threshold = np.minimum(.965,.30+.52*cost/(visible+cost)
                                   +.052*np.log2(max(1.,cap/bb))+.012*(left-2)+.023*prior)
            tight = scores[:,i] >= np.minimum(.98,threshold+.045)
            loose = scores[:,i] >= threshold-.065
            live[i] = np.where(styles[:,i-1],loose,tight)
            sensitivity[i-1] = tight!=loose
            left -= ~live[i]
            bets[i] += live[i]*cost
        return dict(active=live.T,wagers=bets.T,raises=raises,realization=np.ones(n),
                    sensitive=sensitivity.T)
    pot = np.full(n,pot0,np.int64)
    high = np.full(n,h0,np.int64)
    step = np.full(n,last,np.int64)
    funded = (live & (bets<caps[:,None])).sum(axis=0)
    left = live.sum(axis=0)
    first = [s not in p['acted'] and s!=hero for s in seats]
    # A player who has acted can act again only facing a higher price.
    # At the fifth increase (or later) the sole aggressive size is all-in.
    for cycle in range(m+6):
        changed = False
        for i in order:
            if not caps[i]>paid[i]:
                continue
            owes = bets[i] < high
            eligible = live[i] & (bets[i]<caps[i]) & (left>1)
            todo = eligible & (owes | (first[i] & (funded>1)))
            virgin = first[i]
            first[i] = False
            if not np.any(todo):
                continue
            idx = np.flatnonzero(todo)
            old = bets[i,idx]
            price = high[idx]
            call = np.minimum(price,caps[i])
            cost = call-old
            visible = pot[idx]
            short = price>caps[i]
            if short.any():
                visible[short] = (fixed + sum(min(v,caps[i]) for v in dead)
                                  + np.minimum(bets[:,idx[short]],caps[i]).sum(axis=0))
            depth = prior+raises[idx]
            odds = cost/(visible+cost)
            strength = scores[idx,i]
            multi = left[idx]-2
            size = np.log2(np.maximum(1.,call/bb))
            # Absolute price and pot odds both matter. Large shoves cap at a
            # premium threshold, preserving calls from the strongest hands.
            call_cut = np.minimum(.965,.30+.52*odds+.052*size+.012*multi+.023*depth)
            raise_cut = np.minimum(.989,.758+.058*depth+.016*size+.008*multi)
            can = ((price<caps[i]) & (funded[idx]>1)
                   & (virgin | (price-old>=step[idx])))
            def response(offset):
                fold = (cost>0) & (strength<np.minimum(.98,call_cut+offset))
                attack = can & (strength>=np.minimum(.977,raise_cut+offset*.35)) & ~fold
                return fold,attack
            if i:
                tf,ta = response(.045)
                lf,la = response(-.065)
                sensitivity[i-1,idx] |= (tf!=lf)|(ta!=la)
                loose = styles[idx,i-1].astype(bool)
                fold = np.where(loose,lf,tf)
                attack = np.where(loose,la,ta)
            else:
                fold,attack = response(0.)
            out = np.where(fold,old,call)
            if attack.any():
                changed = True
                a = idx[attack]
                h = high[a]
                goal = h+np.maximum(step[a],(pot[a]+cost[attack])*3//4)
                goal = np.where((depth[attack]>=4)|(goal*2>=caps[i]),caps[i],goal)
                out[attack] = goal
                step[a] = np.maximum(step[a],goal-h)
                high[a] = goal
                raises[a] += 1
            live[i,idx] = ~fold
            left[idx] -= fold
            funded[idx] -= fold|(out==caps[i])
            bets[i,idx] = out
            pot[idx] += out-old
        if not changed:
            break
    else:
        raise ArithmeticError('Preflop path exceeded finite increase bound')
    realization = (_realization(live,bets,caps,pot,behind)
                   if target<caps[0] and kind!='FOLD' else np.ones(n))
    return dict(active=live.T,wagers=bets.T,raises=raises,realization=realization,
                sensitive=sensitivity.T)
