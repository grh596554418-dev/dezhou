"""Offline restricted preflop games for immutable decision snapshots, no DB."""
from collections import defaultdict
from functools import lru_cache
from itertools import combinations, product, accumulate
from math import sqrt
from random import Random

from .g54_preflop_approx import audited_snapshot
from .g54.poker_math.cards import DECK
from .g54.poker_math.hand_masks import mask_showdown
from .g54.poker_math.settlement import payout
from .foundation import (derive_limits, positions_by_seat, drop_refund, layer_pots,
                         simulation_rules, take_rake, observed_round, round_value)
from .pf_ranges import strength, weight, hand_class
from .pf_solver import solve_two, solve_many
from .seat_rules import rotate_after


def sizes(menu, high, commit, pot, bb):
    """Physical targets, including the stack endpoint only once."""
    unique = {}
    for item in menu:
        kind = item['action_type']
        lo, hi, step = (item[k] for k in ('min_amount','max_amount','step'))
        targets = {lo, hi}
        if hi > lo:
            for x in (high+fraction*(pot+high-commit) for fraction in (.33,.67,1.,1.5)):
                targets.add(max(lo,min(hi,lo+step*round((x-lo)/step))))
            if high == bb:
                targets.update(x for x in (2*bb,3*bb,5*bb,10*bb)
                               if lo <= x <= hi and (x-lo)%step == 0)
        for x in sorted(targets):
            unique[(kind=='FOLD',x)] = (kind,x)
    return list(unique.values())


def _run(record, samples, seed, iterations):
    bound, menu = audited_snapshot(record)
    state, replay, hero = bound.state, bound.provenance, bound.hero_seat
    prefix = derive_limits(bound, continuation=True)
    ring = replay['legal_rule_profile']['clockwise_dealt_seats']
    positions = positions_by_seat(state.dealer,ring,ring=ring,heads_up_button='SB')
    odd_order = rotate_after(ring,state.dealer)
    bb = replay['blinds'][1]
    ante = bound.ledger.balances('ante')
    paid, stack, high = prefix['committed'], prefix['remaining'], prefix['high']
    active = [hero]+[s for s in ring if s != hero and s in prefix['active']]
    opponents = active[1:]
    moves = sizes(menu,high,paid[hero],state.pot,bb)
    requested = replay['game']=='classic-squid'
    fish = observed_round(state.squid_owners,state.squid_remaining,ring,bb) if requested else None
    history, targets = defaultdict(list), defaultdict(int)
    targets.update(bound.ledger.balances('blind'))
    peak = max(targets.values(),default=bb)
    for row in replay.get('panel_route',()):
        s = row['seat']
        targets[s] += row.get('amount') or 0
        label = row['kind']
        if label in ('raise','bet','call'):
            label = ('reraise' if peak>bb else 'raise') if targets[s]>peak else ('limp' if peak==bb else 'call')
            if targets[s]>peak and not stack[s] and targets[s]==paid[s]:
                label = 'allin'
        peak = max(peak,targets[s])
        history[s].append((label,targets[s]/bb))
    depth = {s:min(paid[s]+stack[s], paid[hero]+stack[hero])/bb for s in opponents}
    deck = [c for c in DECK if c not in state.hero_cards]
    combos = list(combinations(deck,2))
    rng = Random(seed)
    distributions, scores = {}, {}
    for s in opponents:
        distributions[s] = list(accumulate(weight(c,depth[s],positions[s],tuple(history[s])) for c in combos))
        scores[s] = {c:strength(c,depth[s]) for c in combos}
    # Each funded opponent chooses a tight or loose price response before the deal.
    # Short stacks already committed cannot fold. No future raising in this subgame.
    voters = [s for s in opponents if stack[s] and any(max(high,t)>paid[s] for _,t in moves)]
    profiles = list(product((0,1),repeat=len(voters)))
    totals = {(i,*p):[0.]*(len(voters)+1) for i in range(len(moves)) for p in profiles}
    moments = {key:[0.,0.,0.] for key in totals}
    rules = simulation_rules('floor')

    @lru_cache(None)
    def close(i, stay):
        kind,target = moves[i]
        live = set(stay)
        wagers = dict(paid)
        if kind!='FOLD':
            live.add(hero)
            wagers[hero] = target
        for s in stay:
            wagers[s] = min(paid[s]+stack[s],max(high,target))
        drop_refund(wagers,live)
        pots = layer_pots(ante,wagers,live,merge=True)
        _, fees = take_rake(pots,('2c','3c','4c') if len(live)>1 else (),rules,[],big_blind=bb)
        return pots,fees,{s:wagers[s]-paid[s] for s in active}

    for draw in range(samples):
        for attempt in range(2000):
            holes = {s:rng.choices(combos,cum_weights=distributions[s])[0] for s in opponents}
            used = {card for cards in holes.values() for card in cards}
            if len(used)==2*len(opponents):
                break
        else:
            raise ValueError('Range collision budget exhausted')
        holes[hero] = state.hero_cards
        ranks = mask_showdown(rng.sample([x for x in deck if x not in used],5),holes)
        for i,(kind,target) in enumerate(moves):
            price = max(high,target)
            fixed = set(opponents)-set(voters)
            marginal = []
            for j,s in enumerate(voters):
                cost = min(stack[s],price-paid[s])
                if cost<=0:
                    fixed.add(s)
                    continue
                # Exclude chips above this seat's eligible wager cap.
                cap = paid[s]+cost
                visible = sum(ante.values())+sum(min(cap,target if q==hero else x) for q,x in paid.items())
                threshold = .25+cost/(cost+visible)+.018*(len(active)-2)
                threshold += .035 if positions[s].startswith('UTG') else -.035 if positions[s]=='BTN' else 0.
                score = scores[s][holes[s]]
                if score>=min(.98,threshold+.10):
                    fixed.add(s)
                elif score>=threshold-.10:
                    marginal.append((j,s))
            cache = {}
            for p in profiles:
                stay = tuple(sorted(fixed.union(s for j,s in marginal if p[j])))
                if not stay and kind=='FOLD':
                    raise ValueError('Missing remaining claimant')
                if stay not in cache:
                    pots,fees,costs = close(i,stay)
                    utility = []
                    for s in [hero]+voters:
                        chips = payout(pots,fees,ranks,state.dealer,s,clockwise_order=odd_order)-costs[s]
                        squid = round_value(fish.holders,pots[0].eligible,ranks,s,big_blind=bb) if fish else 0.
                        utility.append(chips+squid)
                        if s==hero:
                            hero_parts = chips,squid
                    cache[stay] = utility,hero_parts
                values,(cash,bonus) = cache[stay]
                key = (i,*p)
                for j,v in enumerate(values):
                    totals[key][j] += v
                stats = moments[key]
                stats[0] += cash
                stats[1] += bonus
                stats[2] += values[0]**2
    table = {k:tuple(x/samples for x in v) for k,v in totals.items()}
    if not voters:
        best = max(range(len(moves)), key=lambda i:table[i,][0])
        solution = dict(policies=[[float(i==best) for i in range(len(moves))]],
                        values=[table[best,][0]],gap=0.,method='fixed_showdown')
    elif len(voters)==1:
        # Robust hero margin against either response policy, even when rake varies.
        solution = solve_two([[table[i,j][0] for j in (0,1)] for i in range(len(moves))])
        solution['objective'] = 'restricted maximin, column value is negative hero utility'
    else:
        solution = solve_many(table,iterations=iterations)
        if iterations>=250 and solution['gap']>bb*.1 and iterations<5000:
            solution = solve_many(table,iterations=min(5000,iterations*4))
        solution['objective'] = 'restricted multiplayer external regret'
    rows = []
    for i,(kind,target) in enumerate(moves):
        means, errors, chip, squid = [],[],[],[]
        for p in profiles:
            cash,bonus,m2 = moments[i,*p]
            mean = (cash+bonus)/samples
            means.append(mean)
            chip.append(cash/samples)
            squid.append(bonus/samples)
            errors.append(sqrt(max(0.,m2/samples-mean**2)/(samples-1)))
        rows.append(dict(action=kind,target=target,policy=solution['policies'][0][i],
                         chip_interval=[min(chip),max(chip)],
                         squid_interval=[min(squid),max(squid)] if fish else None,
                         model_interval=[min(means),max(means)],max_mc_se=max(errors),
                         high_sampling_error=samples<400 or max(errors)>bb*.25))
    warnings = []
    if solution['gap']>bb*.1:
        warnings.append('Restricted game deviation exceeds 0.1 BB')
    if samples<400 or max(row['max_mc_se'] for row in rows)>bb*.25:
        warnings.append('Low sample budget or sampling SE exceeds 0.25 BB')
    if requested and not fish:
        warnings.append('Squid status missing, combined EV unavailable')
    return dict(status='approximate',warnings=warnings,hero_class=hand_class(state.hero_cards),hero_position=positions[hero],
                depth_clamped=[s for s,d in depth.items() if not 20<=d<=400],
                effective_bb=depth,history=dict(history),samples=samples,seed=seed,
                voters=voters,actions=rows,solution=solution,profiles=len(profiles),
                metric='chip_plus_squid' if fish else 'chip',squid_unknown=requested and not fish,
                assumptions=['heuristic ranges','binary price responses','no further raises',
                             'check down to showdown','flop seen, floor, main first',
                             'equal future squid risk' if fish else 'no squid adjustment'],
                limitations='Sampling SE excludes abstraction and model bias. No full-game equilibrium guarantee.')


def analyze(record, *, samples=400, seed=51, iterations=250):
    if type(samples)!=int or not 2<=samples<=30000 or type(iterations)!=int or not 1<=iterations<=5000:
        raise ValueError('Invalid offline budget')
    try:
        return _run(record,samples,seed,iterations)
    except (KeyError,ValueError,TypeError,IndexError,AttributeError) as exc:
        return dict(status='unknown',reason=str(exc),actions=[])


if __name__=='__main__':
    import argparse,json
    from pathlib import Path
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot',type=Path)
    parser.add_argument('--samples',type=int,default=400)
    parser.add_argument('--seed',type=int,default=51)
    args=parser.parse_args()
    print(json.dumps(analyze(json.loads(args.snapshot.read_bytes()),samples=args.samples,seed=args.seed),
                     ensure_ascii=False,allow_nan=False,indent=2))
