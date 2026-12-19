"""Replay-only conditional EV of a bound preflop decision; no formal strategy output."""
from collections import Counter
from dataclasses import asdict, dataclass
from functools import lru_cache
from itertools import accumulate, combinations, takewhile
from math import sqrt
from random import Random

from .g54.p1_engine import LegalActionEngine, bind_input
from .g54.p1_rules import derive_limits
from .g54.poker_math.cards import DECK, RANKS
from .g54.poker_math.hand_masks import mask_showdown
from .g54.poker_math.squid_round import observed_round, round_value
from .g54.poker_math.ledger import drop_refund
from .g54.poker_math.settlement import simulation_rules, layer_pots, take_rake, payout
from .seat_rules import positions_by_seat, rotate_after, reopened
from .g54.state import TableState
from .history.raise_responses import bands, first_large_mix, first_large_rows, response_levels, response_mix, scan, shrunk_response
from .history.reviewed import after


@dataclass(frozen=True)
class Assumptions:
    name: str
    response_scale: float = 1.
    large_raise_calls: float = 1.
    realize: float = 1.
    raise_scale: float = 1.
    continue_vs_raise: bool = False
    flop_pressure: bool = False
    hero_payer_weight: float = 1.
    squid_scale: float = 1.
    rake_rounding: str = "floor"


SCENARIOS = (Assumptions("base"),
             Assumptions("looser_calls", response_scale=1.45),
             Assumptions("tighter_calls", response_scale=.65),
             *(Assumptions(f"calls_at_60_x{scale}", large_raise_calls=scale)
               for scale in (1.25, 1.5, 1.75, 2., 2.35)),
             Assumptions("less_showdown_realization", realize=.55),
             Assumptions("no_future_squid_value", squid_scale=0.),
             Assumptions("more_reraises", raise_scale=2.5),
             Assumptions("call_first_reraise", continue_vs_raise=True),
             Assumptions("multiway_flop_pressure", flop_pressure=True),
             Assumptions("hero_higher_payer_risk", hero_payer_weight=3.),
             Assumptions("hero_lower_payer_risk", hero_payer_weight=.3333333333),
             Assumptions("rake_rounded_up", rake_rounding="ceil"))

LIMP_WEIGHT = (3, 7, 10, 5)
BLIND_WEIGHT = (1, 1, 1, 1)


def category(cards):
    low, high = sorted(RANKS.index(card[0]) for card in cards)
    suited = cards[0][1] == cards[1][1]
    if low == high and high >= 10 or high == 12 and low == 11:
        return 3
    if low == high or low >= 9 or high == 12 and low >= 7:
        return 2
    return int(high == 12 or suited and high-low <= 3 or high >= 9 and low >= 5)


def audited_snapshot(record):
    state = dict(record["input_snapshot"]["state"])
    for key in ("visible_cards", "hero_cards", "seats", "stacks", "contributions", "squid_owners"):
        if state.get(key) is not None:
            state[key] = tuple(state[key])
    native = TableState(**state)
    replay = record["input_snapshot"]["replay"]
    if native.street != "preflop" or native.visible_cards != ():
        raise ValueError("This response model is limited to an observed preflop decision.")
    validate_route(replay)
    bound = bind_input(native, replay)
    return bound, LegalActionEngine().generate(bound, derive_limits(bound))



def validate_route(replay):
    route = replay.get("panel_route", ())
    voluntary = [row for row in replay["actions"] if row["kind"] in {"fold","check","wager"}]
    if len(route)!=len(voluntary):
        raise ValueError("Panel route does not match the bound decision prefix")
    for panel, ledger in zip(route,voluntary):
        kind = panel["kind"]
        expected = "wager" if kind in {"call","bet","raise"} else kind
        frames = panel.get("evidence","").split(":",2)
        if (kind not in {"fold","call","check","bet","raise"}
                or len(frames)!=3 or not all(value.isdecimal() for value in frames[:2])
                or not 0<=int(frames[0])<=int(frames[1])<=replay["frame"]
                or (panel["street"],panel["seat"],expected,panel.get("amount"))
                != (ledger["street"],ledger["seat"],ledger["kind"],ledger.get("amount"))):
            raise ValueError("Panel action is unbound or has evidence beyond the decision frame")

def candidates(legal):
    for rule in legal:
        kind = rule["action_type"]
        sizes = ({rule["min_amount"], *[value for value in (24, 36, 60)
                                      if rule["min_amount"] <= value <= rule["max_amount"]]}
                 if kind == "RAISE" else {rule["min_amount"]})
        for size in sorted(sizes):
            if (size-rule["min_amount"])%rule.get("step",1)==0:
                yield kind, size


def response_probability(action, target, current, tier, seat, assumption, model):
    if target <= current:
        return 1.
    if action in {"FOLD", "CALL"}:
        return (0.78, .9, .97, 1.)[tier]
    size = target-current
    if size <= 12:
        base = (.21, .45, .72, .95)[tier]
    elif size <= 30:
        base = (.07, .24, .52, .90)[tier]
    elif size <= 60:
        base = (.025, .10, .36, .82)[tier]
    else:
        base = (.001, .008, .06, .70)[tier]
    delta = model.get(seat,0.) if isinstance(model,dict) else model
    # A match-calibrated fold rate may move the assumed calling odds modestly.
    scale = assumption.response_scale*(assumption.large_raise_calls if target >= 60 else 1.)
    return min(1., max(0., base*scale+delta*min(1, base*4)))


def means(total, samples):
    chip, squid, square = total
    combined = (chip+squid)/samples
    error = sqrt(max(0.,square/samples-combined**2)/samples)
    return dict(chip_ev=chip/samples, squid_ev=squid/samples, total_ev=combined, mc95=1.96*error)


def evaluate(record, *, samples=30_000, seed=1664, use_route=True, history_db=None, model_session=None, shadow_response_model=None, shadow_history_as_of=None, database_ranges=False, profile_snapshot=None):
    bound, legal = audited_snapshot(record)
    native, replay = bound.state, bound.provenance
    hero = bound.hero_seat
    live = tuple(bound.snapshot.active)
    if hero not in live or len(live) < 2 or samples < 1000:
        raise ValueError("Need a verified multiway spot and at least 1000 reproducible draws")
    game = replay["game"]
    squid_requested = game == "classic-squid"
    owners = native.squid_owners
    current_round = observed_round(owners, native.squid_remaining, bound.ledger.dealt, replay["blinds"][1])
    holders = current_round.holders if current_round else frozenset()
    squid = squid_requested and current_round is not None
    squid_missing = ("Need nine dealt seats, confirmed ownership and a matching remaining count"
                     if squid_requested and not squid else None)

    opponents = tuple(seat for seat in live if seat != hero)
    antes = bound.ledger.balances("ante")
    pots_before = bound.ledger.balances("blind", "wager")
    stacks = dict(bound.snapshot.remaining)
    outstanding = max(pots_before.values())
    route = replay["panel_route"]
    raises = [action for action in route if action["kind"] == "raise"]
    sb, bb = replay["blinds"]
    continuation = derive_limits(bound,continuation=True)
    increment = continuation["last_full"]
    limpers = {action["seat"] for action in takewhile(lambda action: action["kind"]!="raise",route)
               if action["kind"]=="call"}
    ring = replay["legal_rule_profile"]["clockwise_dealt_seats"]
    order = rotate_after(ring, native.dealer)
    pos = positions_by_seat(native.dealer,order,ring=order,heads_up_button="SB")
    group_models, adjustments, adopted, history_flow = {}, {}, {}, {}
    daily_cutoff = profile_snapshot.cutoff if profile_snapshot else replay['timestamp']
    daily_connection = profile_snapshot.db if profile_snapshot else None
    eligible = (list(scan(history_db,(sb,bb,game.replace("-","_")),daily_cutoff,
                          replay["source_sha256"],history_flow,connection=daily_connection)) if history_db else [])
    pinned = (model_session.pin(history_db,replay) if model_session is not None and history_db else None)
    selected_model = shadow_response_model if shadow_response_model is not None else pinned
    if shadow_history_as_of is not None and shadow_response_model is None:
        raise ValueError("Later evidence is allowed only in a labeled shadow comparison")
    from .history.response_models import training_allowed
    eligible = [row for row in eligible if training_allowed(row)]
    large_models, large_details = {}, {}
    if squid_requested and (sb,bb)==(3,6) and not raises and len(live)>2:
        historical = first_large_rows(eligible)
        if selected_model is not None:
            if shadow_history_as_of is not None:
                historical = first_large_rows(scan(history_db,(sb,bb,game.replace("-","_")),
                                                   shadow_history_as_of,replay["source_sha256"]))
            allowed = {(row["hand_id"],row["seq"]) for row in historical if training_allowed(row)}
            historical = [row for row in selected_model["rows"]
                          if (row["hand_id"],row["seq"]) in allowed]
        for kind,target in candidates(legal):
            if kind!="RAISE" or target-outstanding<=native.pot:
                continue
            for seat in opponents:
                for callers in range(3):
                    mix, details = first_large_mix(historical,position=pos.get(seat),
                                                   initial_active=len(live),callers=callers)
                    key = target,seat,callers
                    large_models[key] = mix
                    large_details[":".join(map(str,key))] = details
    for kind,target in candidates(legal):
        if kind!="RAISE":
            continue
        for seat in opponents:
            player = replay.get("reviewed_player_ids",{}).get(str(seat))
            effective = min(stacks[hero]-(target-pots_before[hero]),
                            stacks[seat]-max(0,target-pots_before[seat]))
            size,depth = bands(target-outstanding,native.pot,max(0,effective),bb)
            for active in range(2,len(live)+1):
                for prior in (False,True):
                    key = (target,seat,active,prior)
                    group, personal, details = response_levels(eligible,kind="reraise" if raises else "first",
                        active=active,position=pos.get(seat),prior=prior,size=size,depth=depth,player=player)
                    cap = .25 if details["chosen_group"]=="same_format" else .40
                    if group:
                        group_mix = response_mix(group,cap=cap)
                        personal_mix = response_mix(personal,cap=.25)
                        group_models[key] = (group_mix,(0.,0.,0.,0.))
                        adjustments[key] = (group_mix,personal_mix)
                        details.update(group_weight=group_mix[0],personal_weight=personal_mix[0])
                    adopted[":".join(map(str,key))] = dict(player_id=player,size=size,depth=depth,**details)
    deck = tuple(card for card in DECK if card not in native.hero_cards)
    cards = tuple(combinations(deck,2))
    tiers = {hand: category(hand) for hand in cards}
    range_trace = {}
    distributions = {}
    from .g54_conditioning import adjusted_weights, as_route, history_by_id
    identities = {seat:replay.get("reviewed_player_ids",{}).get(str(seat)) for seat in opponents}
    evidence = (history_by_id(history_db,{p for p in identities.values() if p is not None},
                             (sb,bb,game.replace("-","_")),daily_cutoff,replay["source_sha256"],connection=daily_connection)
                if database_ranges and history_db else {})
    prefix = as_route(route,native.street,replay["frame"]) if database_ranges else ()
    for seat in opponents:
        prior = {hand:(LIMP_WEIGHT if use_route and seat in limpers and not database_ranges
                        else BLIND_WEIGHT)[tiers[hand]] for hand in cards}
        if database_ranges:
            prior, range_trace[str(seat)] = adjusted_weights(prior,native.visible_cards,seat,pos,prefix,
                evidence.get(identities[seat],{}),(True,use_route),bb,lambda:None)
        distributions[seat] = tuple(accumulate(float(prior[hand]) for hand in cards))
    totals_by_tier = {str(seat): dict(Counter({tier: sum(
        mass for hand,mass in zip(cards,(distributions[seat][i]-(distributions[seat][i-1] if i else 0)
                                       for i in range(len(cards)))) if tiers[hand]==tier)
        for tier in range(4)})) for seat in opponents}
    choices = tuple(candidates(legal))
    rng = Random(seed)

    @lru_cache(maxsize=None)
    def branch(kind, target, accepted, rounding, reraiser=None, continue_raise=False, flop_folder=None):
        live_now = set(accepted)
        wagers = dict(pots_before)
        extra = 0 if kind=="FOLD" else target-wagers[hero]
        wagers[hero] += extra
        if kind != "FOLD":
            live_now.add(hero)
        for seat in accepted:
            need = (outstanding if kind == "FOLD" else target)-wagers[seat]
            wagers[seat] += min(stacks[seat], max(0,need))
        if reraiser is not None:
            live_now = {reraiser}
            raise_target = max(wagers.values()) + max(increment, target-outstanding)
            wagers[reraiser] = min(pots_before[reraiser]+stacks[reraiser], raise_target)
            if continue_raise and kind!="FOLD":
                extra = min(stacks[hero], wagers[reraiser]-pots_before[hero])
                wagers[hero] = pots_before[hero]+extra
                live_now.add(hero)
        if flop_folder is not None:
            live_now.remove(hero)
        owner, refund = drop_refund(wagers,live_now)
        pots = layer_pots(antes, wagers, live_now, merge=True)
        if not all(pot.eligible for pot in pots):
            raise ValueError("Modeled action leaves a pot with no eligible player")
        rules = simulation_rules(rounding)
        _, fees = take_rake(pots, ("2c","3c","4c") if len(live_now)>1 or flop_folder is not None else (), rules, [],big_blind=bb)
        return live_now,pots,fees,extra-(refund if owner==hero else 0)

    cases = [("baseline", SCENARIOS[0], {}), ("group_history", SCENARIOS[0], group_models)]
    if large_models:
        cases.append(("legacy_group",SCENARIOS[0],group_models))
    cases.extend((scenario.name,scenario,adjustments) for scenario in SCENARIOS)
    accum = {name: {action:[0.,0.,0.] for action in choices} for name,_,_ in cases}
    absolute = {name: dict.fromkeys(choices,0.) for name,_,_ in cases}
    applied = {name:Counter() for name in ("group_history","base")}
    responses = {name:{action:Counter() for action in choices} for name,_,_ in cases}
    branch_totals = {name:{action:{} for action in choices if action[0]=="RAISE"}
                     for name,_,_ in cases}
    sequential_uses = {name:Counter() for name in applied}
    response_order = tuple(s for s in rotate_after(ring,hero) if s in opponents)
    for _ in range(samples):
        for attempt in range(10000):
            hands = {seat:rng.choices(cards,cum_weights=distributions[seat])[0] for seat in opponents}
            used = {card for hand in hands.values() for card in hand}
            if len(used)==2*len(opponents):
                break
        else:
            raise ValueError("No compatible joint holdings within sampling budget")
        board = rng.sample([card for card in deck if card not in used],5)
        hands[hero] = native.hero_cards
        ranks = mask_showdown(board,hands)
        uniforms = {seat:rng.random() for seat in opponents}
        for name,assumption,model in cases:
            payoffs = {}
            for kind,target in choices:
                effective = outstanding if kind=="FOLD" else target
                accepted = []
                reraiser = None
                active_count = len(live)-(kind=="FOLD")
                caller_count = 0
                for seat in response_order:
                    if kind=="FOLD" and active_count==1:
                        if not accepted:
                            accepted.append(seat)
                        break
                    tier = tiers[hands[seat]]
                    u = uniforms[seat]
                    if not stacks[seat]:
                        accepted.append(seat)
                        continue
                    full = max(increment,effective-outstanding)
                    can_raise = (stacks[seat]+pots_before[seat] >= effective+full
                                 and reopened(seat,continuation["acted"],effective,full)
                                 and any(other!=seat and stacks[other]+pots_before[other]>effective
                                         for other in live if kind!="FOLD" or other!=hero)
                                 and all(stacks[s]+pots_before[s]>effective for s in live
                                         if s!=seat and (s!=hero or kind!="FOLD")))
                    raise_rate = (.12 if tier == 3 else .025 if tier == 2 else 0.) if (
                        (kind == "RAISE" or kind in {"CALL","FOLD"} and (seat == replay["big_blind"] and not raises or bool(raises) and pots_before[seat]<outstanding)) and can_raise and target < 135) else 0.
                    raise_rate *= assumption.raise_scale
                    facing = pots_before[seat]<effective
                    tally = responses[name][kind,target]
                    if facing:
                        tally["opportunities"] += 1
                    prob = response_probability(kind,min(effective,pots_before[seat]+stacks[seat]),
                                                pots_before[seat],tier,seat,assumption,0.)
                    call_rate = (1-raise_rate)*prob
                    prior_call = bool(caller_count)
                    large_key = (target,seat,min(2,caller_count))
                    sequential = (large_models.get(large_key) if kind=="RAISE" and facing
                                  and name not in {"baseline","legacy_group"} else None)
                    entry = model.get((target,seat,active_count,prior_call)) if kind=="RAISE" and facing else None
                    if sequential and sequential[0]:
                        if name in sequential_uses:
                            sequential_uses[name][large_key] += 1
                        entry = (sequential,entry[1] if entry else (0.,0.,0.,0.))
                    if entry:
                        if name in applied and not (sequential and sequential[0]):
                            applied[name][target,seat,active_count,prior_call] += 1
                        group_mix, personal_mix = entry
                        rates = (1-raise_rate-call_rate,call_rate,raise_rate)
                        rates = shrunk_response(rates,group_mix)
                        _, call_rate, observed_raise = shrunk_response(rates,personal_mix)
                        if can_raise and target<135:
                            raise_rate = observed_raise
                        else:
                            call_rate += observed_raise
                    if u < raise_rate:
                        if facing:
                            tally["reraise"] += 1
                        reraiser = seat
                        break
                    if u < raise_rate+call_rate:
                        if facing:
                            tally["call"] += 1
                        accepted.append(seat)
                        caller_count += facing
                    else:
                        if facing:
                            tally["fold"] += 1
                        active_count -= 1
                flop_bettor = None
                if (assumption.flop_pressure and kind not in {"FOLD","ALL_IN"} and reraiser is None
                        and target < pots_before[hero]+stacks[hero]
                        and len(accepted)>=2 and category(native.hero_cards)<2):
                    from .g54.poker_math.hand_masks import mask_rank
                    flop = tuple(board[:3])
                    if mask_rank((*flop,*native.hero_cards))[0] == 0:
                        flop_bettor = next((seat for seat in accepted
                                           if stacks[seat]>target-pots_before[seat]
                                           and mask_rank((*flop,*hands[seat]))[0]>=1),None)
                remaining,pots,fees,cost = branch(kind,target,tuple(accepted),assumption.rake_rounding,reraiser,
                    assumption.continue_vs_raise and reraiser is not None,flop_bettor)
                cash = (payout(pots,fees,ranks,native.dealer,hero,clockwise_order=order) if hero in remaining else 0)
                paid_value = round_value(holders,pots[0].eligible,ranks,hero,assumption.hero_payer_weight,
                                         big_blind=bb) if squid else 0.
                payoff = cash*(assumption.realize if len(remaining)>1 else 1.)-cost
                payoffs[kind,target] = (payoff,paid_value,caller_count,reraiser is not None)
            reference_cash, reference_squid = next((v[:2] for k,v in payoffs.items() if k[0]=="FOLD"),(0.,0.))
            for action,(cash,fish,ncall,reraise) in payoffs.items():
                # Use the fold path as zero for both accounts, on the same board and hand draw.
                chip = cash-reference_cash
                fish = (fish-reference_squid)*assumption.squid_scale*assumption.realize
                acc = accum[name][action]
                acc[0] += chip
                acc[1] += fish
                acc[2] += (chip+fish)**2
                absolute[name][action] += payoffs[action][1]*assumption.squid_scale
                if action in branch_totals[name]:
                    stats = branch_totals[name][action].setdefault((min(ncall,2),reraise),[0,0.,0.])
                    stats[0] += 1
                    stats[1] += chip
                    stats[2] += fish
    results = {name:{f"{a}:{t}":means(values,samples) for (a,t),values in table.items()} for name,table in accum.items()}
    for name,table in absolute.items():
        for (action, target), value in table.items():
            results[name][f"{action}:{target}"]["absolute_squid_ev"] = value/samples
    for name, table in responses.items():
        for (action,target), tally in table.items():
            results[name][f"{action}:{target}"]["simulated_responses"] = {
                **{key:tally[key] for key in ("opportunities","fold","call","reraise")},
                "call_rate":tally["call"]/tally["opportunities"] if tally["opportunities"] else None,
            }
    for name,table in branch_totals.items():
        for (action,target), branches in table.items():
            results[name][f"{action}:{target}"]["hand_response"] = [
                dict(callers=count, reraise=reraise, frequency=n/samples,
                     conditional_chip_ev=chip/n, squid_ev=None if squid_missing else fish/n,
                     chip_contribution=chip/samples, squid_contribution=None if squid_missing else fish/samples)
                for (count,reraise),(n,chip,fish) in sorted(branches.items())]
    for target,seat,callers in large_models:
        key = f"{target}:{seat}:{callers}"
        large_details[key]["simulated_uses"] = {
            name:tally[target,seat,callers] for name,tally in sequential_uses.items()}
    best = {name:max(table,key=lambda action:table[action]["total_ev"]) for name,table in results.items()}
    reference, proposed = best["baseline"],best["base"]
    effects = {name:table[proposed]["total_ev"]-table[reference]["total_ev"] for name,table in results.items() if name!="baseline"}
    minimum = min(effects.values())
    # Sum of marginal half-widths is conservative for the within-trial difference.
    robust = proposed != reference and all(
        effects[name]>table[proposed]["mc95"]+table[reference]["mc95"]
        for name,table in results.items() if name!="baseline")
    for key in adopted:
        parsed = key.split(":")
        branch_key = (*map(int,parsed[:3]),parsed[3]=="True")
        adopted[key]["simulated_uses"] = {name:tally[branch_key] for name,tally in applied.items()}
    stable = len(set(best.values()))==1
    if squid_missing:
        for table in results.values():
            for row in table.values():
                row["squid_ev"] = row["total_ev"] = row["absolute_squid_ev"] = None
    return dict(status="OFFLINE_MATHEMATICAL_APPROXIMATION", recommendation=None, game=game, conditional_ranking=not stable,
                eligible_history_opportunities=len(eligible), history_flow=history_flow, sequential_large_history=large_details,
                response_model_id=selected_model["model_id"] if selected_model else None,
                response_model_mode=("SHADOW_LATER_EVIDENCE" if shadow_history_as_of is not None else
                                     "SHADOW" if shadow_response_model is not None else "PINNED" if pinned else "V13_AS_OF"),
                shadow_history_as_of=shadow_history_as_of,
                squid_missing=squid_missing, ranking_basis="CHIP_ONLY" if squid_missing else "COMBINED",
                source_sha256=replay["source_sha256"], frame=replay["frame"], samples=samples, seed=seed,
                active_seats=live, hero_cards=native.hero_cards, pot=native.pot, dealt_seats=bound.ledger.dealt,
                holdings=sorted(holders), remaining_squid=native.squid_remaining, range_tier_mass=totals_by_tier,range_profile_trace=range_trace,
                profile_snapshot=profile_snapshot.metadata() if profile_snapshot else None,
                assumptions=[asdict(s) for s in SCENARIOS], adopted_history=adopted, route=replay["panel_route"],
                model=dict(ranges={"limpers":LIMP_WEIGHT,"blinds":BLIND_WEIGHT},
                           future_betting="none; clockwise fold/call/raise; first raise ends branch with hero and others folding; otherwise checkdown",
                           fee="3% capped at 18, no flop no drop, main first; rounding stressed",
                           squid="unique nonholder wins fish; remaining payer uniform; 6 BB and 1:1 modeling assumption",
                           value_basis="incremental vs fold, separately by component",
                           raise_model="First funded raise uses 12% premium or 2.5% strong; disabled versus jam or targets >=135",
                           sampling="weighted private hands without overlaps; board drawn from remaining deck"),
                estimates=results, leading_actions=best,
                guard=dict(outcome="ADJUSTMENT_SUPPORTED" if robust else "BASELINE_RETAINED",
                           baseline=reference, proposal=proposed, modeled_choice=proposed if robust else reference,
                           scenario_advantage=effects, worst_advantage=minimum,
                           reason="All stress cases clear sampling bands" if robust else
                                  "Same leading action or advantage does not survive every scenario and sampling band"))
