"""Conditional offline EV with bounded sequential action and checkdown runouts."""
from bisect import bisect_right
from datetime import datetime
from time import perf_counter
from .paired71 import Paired, BATCH, LOOKS
from . import match105
from .effective75 import contestable, facing_for, initial_wagers
from collections import Counter
from functools import lru_cache
from itertools import accumulate, combinations
from random import Random

from .g54.p1_engine import LegalActionEngine, bind_input
from .g54.p1_rules import derive_limits
from .g54.poker_math.cards import DECK
from .g54.poker_math.hand_masks import mask_rank, mask_showdown
from .g54.poker_math.squid_round import observed_round
from .seat_rules import reopened, raise_increment, positions_by_seat, rotate_after
from .g54.poker_math.settlement import simulation_rules, layer_pots, take_rake, pot_winners
from .g54.state import TableState
from .g54_conditioning import adjusted_weights, as_route, history_by_id
from .g54_preflop_approx import drop_refund, means, payout, round_value, validate_route
from .history.raise_responses import bands, response_levels, response_mix, scan, shrunk_response
from .history.response_models import training_allowed
from .offline_review.ranges import strength


def betting_round(initial, wagers, hero_action, choose, *, max_raises=3, contextual=False,
                  include_active=False):
    """Continue verified street order. At the depth limit, suppress raises only.

    The policy sees its own effective price. Reopening, chip movements and
    refunds always use the original street targets. Context is read-only.
    """
    order = tuple(initial["order"])
    count = len(order)
    cursor = 0
    active, pending = initial["active"].copy(), initial["pending"].copy()
    stacks = initial["remaining"].copy()
    commits = initial["committed"].copy()
    acted = initial["acted"].copy()
    wagers = wagers.copy()
    high, increment = initial["high"], initial["last_full"]
    raises, callers = initial["raises"], initial["callers"]
    facing = initial["facing"]
    before = initial.get("facing_wagers")
    actions = []
    capped = 0
    funded = {seat for seat in active if stacks[seat]}
    pending &= funded
    wager_sum = sum(wagers.values())
    while pending and len(active)>1:
        if len(funded)<=1:
            pending = {seat for seat in pending if commits[seat]<high}
        if not pending:
            break
        # Cursor rotation preserves the supplied ring, including gaps and
        # seats brought back into the action after a new increase.
        if cursor == count:
            cursor = 0
        if order[cursor] not in pending:
            for _ in range(count):
                cursor = (cursor+1) % count
                if order[cursor] in pending:
                    break
            else:
                raise ValueError("Pending seat is absent from the action order")
        seat = order[cursor]
        cursor += 1
        due = high-commits[seat]
        ceiling = commits[seat]+stacks[seat]
        can_raise = (len(funded)>1 and ceiling>high
                     and reopened(seat,acted,high,increment))
        minimum = min(ceiling, high+increment) if can_raise else None
        if actions or (contextual and hero_action is None):
            if minimum is not None and raises-initial["raises"]>=max_raises:
                minimum = None
                capped += 1
            if high<=ceiling:
                call, price, total = high, facing, wager_sum
            else:
                limit = wagers[seat]+stacks[seat]
                call = ceiling
                price = facing_for(facing,high,ceiling,before,limit)
                total = contestable(wagers,limit)
            if contextual and include_active:
                kind, target = choose(seat, call-commits[seat], call, minimum, len(active),
                                      callers, raises, price, total, stacks,
                                      context=(pending,funded,commits,wagers,high), active_seats=active)
            else:
                kwargs = {}
                if contextual:
                    kwargs['context'] = (pending, funded, commits, wagers, high)
                if include_active:
                    kwargs["active_seats"] = active
                kind, target = choose(seat, call-commits[seat], call, minimum, len(active),
                                      callers, raises, price, total, stacks, **kwargs)
        else:
            kind, target = hero_action
        if type(target) is not int or target<0 or kind not in {"CHECK","FOLD","BET","RAISE","CALL","ALL_IN"}:
            raise ValueError("Invalid modeled action or amount")
        if kind=="CHECK" and (due or target!=commits[seat]):
            raise ValueError("Illegal modeled check")
        if kind=="CALL" and (not due or target!=min(high,ceiling)):
            raise ValueError("Illegal modeled call")
        if kind=="ALL_IN" and target!=ceiling:
            raise ValueError("Illegal modeled all-in")
        if kind in {"BET","RAISE"} and (target<=high or (kind=="BET")!=(high==0)):
            raise ValueError("Illegal modeled aggression")
        if kind=="FOLD":
            if target not in (0,commits[seat]):
                raise ValueError("Fold cannot change the commitment")
            active.remove(seat)
            funded.remove(seat)
        elif kind!="CHECK":
            increased = target>high
            if increased:
                if minimum is None or not minimum<=target<=ceiling:
                    raise ValueError("Illegal modeled increase")
                change = target-high
                before = wagers.copy()
                facing = (change, wager_sum, seat)
                increment = raise_increment(high,target,increment,ceiling)
                high, raises, callers = target, raises+1, 0
            elif due:
                if target!=min(high,ceiling):
                    raise ValueError("Illegal modeled call")
                callers += 1
            paid = target-commits[seat]
            stacks[seat] -= paid
            commits[seat] = target
            wagers[seat] += paid
            wager_sum += paid
            if not stacks[seat]:
                funded.remove(seat)
            # Only an increase creates a new response opportunity.
            if increased:
                pending.update(funded)
        acted[seat] = high
        pending.discard(seat)
        actions.append((seat,kind,target))
    owner, refund = drop_refund(commits,active)
    wagers[owner] -= refund
    return active, wagers, actions, capped, refund


def response_prior(tier, *, pay, effective, increase, pot, stack, all_in, raises, active, position, bb):
    """Conditional heuristic. Pressure uses the pot before the latest increase."""
    price = pay/max(bb,pot)
    deep = all_in and pay>=40*bb and price>=2
    kind = "deep_all_in" if deep else "reraise" if raises>1 else "first"
    shape = (.35,.65,.92)[tier]
    exponent = (1.6,1.25,.85)[tier] if deep else (1.15,.95,.70)[tier]
    crowd = 1/(1+.09*max(0,active-2))
    positional = 1.06 if position in {"BTN","CO"} else .96 if position in {"SB","BB"} else 1
    commitment = pay/max(bb,stack,effective)
    size = min(increase,pay)/max(bb,pot)
    continuation = min(.99,shape*crowd*positional/
                       ((1+price+.25*size)**exponent*(1+.18*commitment)))
    aggression = (.02,.12,.32)[tier]/(1+price) if not all_in else 0.
    return kind,(1-continuation,continuation*(1-aggression),continuation*aggression)


class SquidContinuations:
    """Only the first pot can change the future round. Cache each possible transition."""
    def __init__(self, state, weights, hero, reference):
        from .squid57 import forecast
        self.round = state
        self.hero = hero
        self.reference = reference
        self.after = {None: forecast(state, weights)}
        for seat in range(1,10):
            if seat not in state.holders:
                self.after[seat] = forecast(state.after_hand(seat), weights)
        self.counts = Counter()
        self.info = dict(current=self.after[None], weights=list(weights) if weights is not None else [1]*9,
                         hero=hero, reference=reference, holders=sorted(state.holders),
                         remaining=8-len(state.holders),
                         assumption="Fixed relative weights for the next new holder, conditional on progress. No empirical fit.")

    def observe(self, move, winners):
        award = self.round.award_for_pot(set(winners))
        self.counts[move,award] += 1
        return self.after[award]['transfer'][self.hero]

    def summary(self, move, n):
        def average(action, field, seat):
            return sum(self.counts[action,k]*v[field][seat] for k,v in self.after.items())/n
        seats = range(1,10)
        return dict(award={s:self.counts[move,s]/n for s in seats},
                    no_award=self.counts[move,None]/n,
                    payer={s:average(move,'payer',s) for s in seats},
                    transfer={s:average(move,'transfer',s) for s in seats},
                    reference_transfer=average(self.reference,'transfer',self.hero))


def _bluff_evidence(street, evidence, players):
    """Count known showdown hands with aggression on this street, not intentions.

    Reveals are selected by the path to showdown. Neither aggression frequencies
    nor the subset that survives to showdown supplies a population bluff rate.
    """
    matched = set()
    for player in players:
        item = evidence.get(player, {})
        if item.get("status") != "PASSED_TO_ENGINE":
            continue
        shown = {row["hand_id"] for row in item.get("shows", ())
                 if row["kind"]=="showdown" and len(row.get("cards") or ())==2
                 and len(set(row["cards"]))==2 and all(c in DECK for c in row["cards"])}
        for hand, stage, action, *_ in item.get("modeled_reveals", ()):
            if hand in shown and stage==street and action in ("bet","raise"):
                matched.add(hand)
    return dict(rate=None, reason="showdown_selection_bias" if matched else "action_only",
                showdown_aggression_hands=len(matched))


def _calibration_summary(models, action_counts, plans, regimes, street, cutoff,
                         available, samples_db, evidence, players):
    """Audit candidate-specific simulations separately from historical sample sizes."""
    group = personal = blended = 0
    for key, entry in models.items():
        entry["action_uses"] = [
            dict(action=k, target=t, uses=n, included=(k,t) in plans)
            for (k,t),n in action_counts[key].items()]
        n = entry["simulated_uses"]
        used_group = entry["net_group_weight"] > 0
        used_player = entry["personal_weight"] > 0
        group += n * used_group
        personal += n * used_player
        blended += n * (used_group or used_player)
    reason = (None if blended else "no_history" if not available else
              "no_eligible_samples" if not samples_db else
              "no_eligible_response" if not models else "no_supported_context")
    return dict(street=street,cutoff=cutoff,unit="current_street_simulated_opponent_responses",
                group_uses=group,personal_uses=personal,generic_uses=sum(regimes.values())-blended,
                blended_uses=blended,fallback_reason=reason,
                bluff=_bluff_evidence(street,evidence,players))


def evaluate(record, *, history_db=None, profile_snapshot=None, samples=None, seed=21,
             max_raises=3, preflop_baseline=False,postflop_baseline=False,multiway_baseline=False,
             budget=300000,squid_weights=None,legacy_postflop=False,legacy_preflop=False, refine=False, continuation=False,baseline73=False,
             sampling_risk=False, adaptive_cap=None, root_size121=None, simulation127=None, observe211=None):
    from .advice184 import checkpoint
    checkpoint()
    if not baseline73 and "dynamic164" in record.get("input_snapshot",{}).get("replay",{}):
        raise ValueError("Dynamic rounds require the unified decision model")
    if simulation127 is not None:
        from .jam127 import settings, tilt
        if not baseline73 or record["input_snapshot"]["replay"].get("table_id")!="offline121":
            raise ValueError("Experimental responses are restricted to synthetic engine training")
        simulation127 = settings(simulation127)
    if root_size121 is not None and (not baseline73 or root_size121 not in ("narrow","wide")):
        raise ValueError("Expected a supported offline baseline sizing recipe")
    if adaptive_cap is not None and not (baseline73 and refine):
        raise ValueError("Adaptive sampling requires the training baseline with refine=True")
    if baseline73:
        from . import base73,prebase73,continuation73,sampling76
        if any((legacy_preflop,legacy_postflop,multiway_baseline,postflop_baseline,preflop_baseline)) or squid_weights is not None:
            raise ValueError("Base 1.0 requires the unified current rule model")
    if refine:
        if samples not in (None,BATCH) or multiway_baseline or preflop_baseline or postflop_baseline:
            raise ValueError("Refinement requires the 400-draw training pilot")
        samples=BATCH
        started=perf_counter()
    if multiway_baseline:
        from .multi55 import analyze
        return analyze(record,samples=samples,seed=seed,max_raises=max_raises,budget=budget,squid_weights=squid_weights)
    if samples is None:
        samples=2000
    if postflop_baseline:
        from .post_baseline53 import analyze
        return analyze(record,samples=samples,seed=seed,squid_weights=squid_weights)
    if preflop_baseline=='v52':
        from .pf_refine52 import analyze
        return analyze(record,seed=seed,squid_weights=squid_weights)
    if preflop_baseline:
        if squid_weights is not None:
            raise ValueError("Use preflop_baseline='v52' for weighted squid")
        from .preflop_baseline import analyze
        return analyze(record,samples=samples,seed=seed)
    if not 1<=samples<=30000 or not 0<=max_raises<=5:
        raise ValueError("Offline budget must be 1–30000 draws and 0–5 modeled increases")
    grouped = baseline73 and samples >= BATCH and samples % sampling76.GROUP == 0
    fixed_risk = sampling_risk and not refine
    if fixed_risk and not grouped:
        raise ValueError("Fixed risk comparison requires baseline and full groups, at least 400 draws")
    payload = record["input_snapshot"]
    fields = payload["state"].copy()
    for key in ("visible_cards","hero_cards","seats","stacks","contributions","squid_owners"):
        if fields.get(key) is not None:
            fields[key] = tuple(fields[key])
    state, replay = TableState(**fields), payload["replay"]
    validate_route(replay)
    bound = bind_input(state,replay)
    limits = derive_limits(bound)
    initial = derive_limits(bound,continuation=True)
    hero, street = bound.hero_seat, state.street
    legal = LegalActionEngine().generate(bound,limits)
    route = as_route(replay["panel_route"],street,replay["frame"])
    if len(route)!=len(replay["panel_route"]):
        raise ValueError("Incomplete or post-decision action route")
    antes = bound.ledger.balances("ante")
    wagers = initial_wagers(bound.ledger, street, initial)
    ante_total = sum(antes.values())
    if not baseline73 and not initial["raises"]:
        initial["callers"] = 0  # The legacy model ignored limpers before the first raise.
    sb, bb = replay["blinds"]
    game = (sb,bb,replay["game"].replace("-","_"))
    cutoff = profile_snapshot.cutoff if profile_snapshot else replay["timestamp"]
    if baseline73 and profile_snapshot:
        # Pin at hand start, but never move a historical replay's cutoff forward.
        pinned = datetime.fromisoformat(cutoff)
        if pinned.utcoffset() is None:
            raise ValueError("A history cutoff requires a time zone")
        if pinned > datetime.fromisoformat(replay["timestamp"]):
            cutoff = replay["timestamp"]
    connection = profile_snapshot.db if profile_snapshot else None
    order = replay["legal_rule_profile"]["clockwise_dealt_seats"]
    if baseline73:
        from .range94 import action_evidence, positions_for_history, reviewed_ids
        identifiers, identity_issues = reviewed_ids(replay, order)
        historical = positions_for_history(state.dealer, order)
    else:
        identifiers = {int(s):p for s,p in replay.get("reviewed_player_ids",{}).items()}
    evidence = history_by_id(history_db,set(identifiers.values())-{None},game,cutoff,
                             replay["source_sha256"],connection=connection,sizing76=baseline73) if history_db else {}
    if baseline73:
        for seat, player in tuple(identifiers.items()):
            if seat == hero:
                continue
            record94 = evidence.get(player, {})
            if (record94.get("canonical_name") == "Zoom11" or
                    record94.get("status") in ("PLAYER_ID_NOT_FOUND", "LOOKUP_ERROR")):
                identity_issues[seat] = "unverified_opponent"
                del identifiers[seat]
    samples_db = [row for row in scan(history_db,game,cutoff,replay["source_sha256"],
                                      connection=connection,exclude_hero=baseline73)
                  if training_allowed(row)] if history_db and street=="preflop" else []
    if street!="preflop" and history_db:
        from .history.postscan67 import scan as postscan
        samples_db = [r for r in postscan(history_db,game,cutoff,replay["source_sha256"],connection=connection)
                      if r["street"]==street]
        # The older SQL scanner returns untagged rows. Its WHERE clause binds
        # the entire result to game. Never fill blanks in a mixed tagged batch.
        if baseline73 and samples_db and not any(
                k in row for row in samples_db for k in ("game", "sb", "bb", "mode")):
            samples_db = [dict(row, game=game) for row in samples_db]
    from . import jam171
    jam_indexes = {}
    if baseline73 and samples_db:
        if street == "preflop" and replay.get("data_class") != "DEMO":
            jam_indexes = jam171.indexes(samples_db, game)
        from .history.calibration77 import prepare
        samples_db = prepare(samples_db,street,game=game)
    ordered = rotate_after(order,state.dealer)
    positions = positions_by_seat(state.dealer,order,ring=order,heads_up_button="SB")
    deck = tuple(c for c in DECK if c not in (*state.visible_cards,*state.hero_cards))
    if baseline73 and street=="preflop" and not state.visible_cards:
        from .preflop103 import deck_for
        deck = deck_for(state.hero_cards)
    combos = tuple(combinations(deck,2))
    prior = dict.fromkeys(combos,1)
    scores = {hand:strength(hand,state.visible_cards) for hand in combos}
    follow=baseline73 or (continuation and street!="preflop" and not legacy_postflop)
    if follow:
        from .response55 import choose as opening
        from .future72 import continue_streets
        if baseline73:continue_streets=continuation73.continue_streets
        capacity={s:wagers[s]+initial["remaining"][s] for s in ordered}
        next_random=Random(f"future72:{seed}").random
        progress=Counter()
        if baseline73:
            progress["unified_response"] = True
    legacy = legacy_preflop if street=="preflop" else legacy_postflop
    hero_tier = strength(state.hero_cards,state.visible_cards)
    opponents = sorted(initial["active"]-{hero})
    distribution, range_audit = {}, {}
    range_options = {}
    if baseline73:
        from .ranges75 import preflop_contexts
        from .ranges78 import postflop_contexts
        # Use the existing BTN/SB preflop prior only for two dealt seats.
        # A multiway pot that later becomes heads-up retains its blind roles.
        range_options["preflop"] = preflop_contexts(bound, route, historical)
        range_options["postflop"] = postflop_contexts(bound, route, positions)
        contexts94 = action_evidence(bound, route, state.dealer, order, historical, **range_options)
        if state.visible_cards:
            # Audit earlier decisions before applying later public card removal.
            hidden = (card for card in DECK if card not in state.hero_cards)
            range_options["prefix_support"] = dict.fromkeys(combinations(hidden,2),1.)
    for seat in opponents:
        checkpoint()
        weights, audit = adjusted_weights(prior,state.visible_cards,seat,historical if baseline73 else positions,route,
                                          evidence.get(identifiers.get(seat),{}),(True,True),bb,checkpoint,
                                          **range_options)
        if simulation127 and "range_power" in simulation127:
            from .ranges128 import integral_reweight
            weights = integral_reweight(weights,simulation127["range_power"])
        distribution[seat] = tuple(accumulate(map(float,weights.values())))
        tier_mass = Counter()
        for hand, weight in weights.items():
            tier_mass[scores[hand]] += weight
        total = sum(tier_mass.values())
        if baseline73:
            audit["legal_combos"] = len(weights)
            audit["history_position"] = historical[seat]
            audit["identity_issue"] = identity_issues.get(seat)
            if seat in identity_issues:
                audit["profile_status"] = "IDENTITY_CONFLICT"
            for step in audit["route"]:
                step["context94"] = contexts94[step["sequence"]]
        range_audit[seat] = dict(player_id=identifiers.get(seat), baseline="uniform physical combos",
                                 updated_mass={tier:mass/total for tier,mass in tier_mass.items()}, **audit)
    if baseline73:
        rule=next((r for r in legal if r['action_type'] in ('BET','RAISE')),None)
        lo,hi,step=(rule['min_amount'],rule['max_amount'],rule['step']) if rule else (None,None,1)
        high=initial['high']
        paid=initial['committed'][hero]
        remaining=initial['remaining']
        due=max(0,high-paid)
        if street=="preflop":
            from . import short109
            def short_bb(seat, cost, target, minimum, active, callers, raises, pot, last, all_in):
                return short109.eligible(game=replay["game"],dealt=len(order),bb=bb,
                    ante=antes[seat],position=historical[seat],due=cost,call=target,
                    minimum=minimum,active=active,callers=callers,raises=raises,
                    total=pot,last=last,all_in=all_in)
            ceiling=paid+remaining[hero]
            limit=wagers[hero]+remaining[hero]
            facing=facing_for(initial["facing"],high,ceiling,initial["facing_wagers"],limit)
            plan=prebase73.plan(state.hero_cards,position=historical[hero],bb=bb,high=min(high,ceiling),committed=paid,
                   matchable=prebase73.matched_stack(hero,initial["active"],capacity,paid),
                   stack=remaining[hero],pot=ante_total+contestable(wagers,limit),active=len(opponents)+1,raises=initial['raises'],
                   callers=initial['callers'],minimum=lo,maximum=hi,step=step,
                   last=not(initial['pending']-{hero}),
                   facing=(facing[0],facing[1]+ante_total,facing[2]) if facing else None,
                   all_in=bool(facing and (remaining[facing[2]]==0 or high>=ceiling)))
            price = plan["price76"]
            if short_bb(hero,price["cost"],plan["call_to"],lo,len(opponents)+1,
                        initial["callers"],initial["raises"],price["contestable"],
                        not(initial["pending"]-{hero}),price["effective_all_in"]):
                plan = short109.apply_plan(plan,state.hero_cards)
        elif rule:
            effective=max(0,min(remaining[hero]-due,max(remaining[s]-max(0,high-initial['committed'][s]) for s in opponents)))
            plan=continuation73.postflop_plan(state.visible_cards,pot=state.pot,high=high,due=due,
                   effective=effective,active=len(opponents)+1,position=positions.get(hero),lo=lo,hi=hi,step=step)
        else:
            plan=dict(targets=[],route="no_raise")
        from .sizing106 import expand
        plan = expand(plan, rule, initial, hero)
        if root_size121 is not None:
            from .engine121 import expand_root
            plan = expand_root(plan,rule,initial,hero,state.pot,root_size121)
    choices = []
    for rule in legal:
        kind, lo, hi = rule["action_type"],rule["min_amount"],rule["max_amount"]
        targets = {lo}
        if baseline73 and kind in {"BET","RAISE"}:
            targets={t for t in plan['targets'] if lo<=t<=hi and (t-lo)%rule['step']==0} or {lo}
        elif kind in {"BET","RAISE"}:
            targets |= {size for size in ((24,36,60) if street=="preflop" else
                        (initial["high"]+state.pot//2,initial["high"]+state.pot)) if lo<=size<=hi}
        choices.extend((kind,t) for t in sorted(targets) if (t-lo)%rule["step"]==0)
    # Two legal button names can commit the same final chip. Compare once.
    if refine or baseline73:
        targets={t for k,t in choices if k=="ALL_IN"}
        choices=[(k,t) for k,t in choices if t not in targets or k not in ("BET","RAISE")]
        calls={t for k,t in choices if k=="CALL"}
        choices=[(k,t) for k,t in choices if k!="ALL_IN" or t not in calls]
    # Compare two continuation plans for a single free check. Choose once
    # across all draws, never per runout. No extra legal button is created.
    check=next((m for m in choices if m[0]=="CHECK"),None)
    passive=("CHECK_FREE",check[1]) if follow and check and street!="river" else None
    if passive:choices.append(passive)
    rng = Random(seed)
    audit_models = {}
    audit_uses = Counter()
    action_counts = {}
    from .offline_review import impact148
    effects148 = {}

    @lru_cache(maxsize=4096)
    def response_mix_for(seat, active, callers, raises, size, depth, jam_band=None):
        if baseline73:
            from .history.calibration77 import mixes as mixes77
            source = samples_db if jam_band is None else jam_indexes[jam_band]
            group, personal, audit = mixes77(source,street=street,kind="first" if raises<=1 else "reraise",
                active=active,position=historical[seat],prior=callers>0,size=size,depth=depth,
                player=identifiers.get(seat))
            context = seat,active,callers,raises,size,depth
            key = str(context if jam_band is None else (*context,jam_band))
            if jam_band is not None:
                audit.update(certified_jam171=True, price_band171=jam_band)
            audit_models[key] = dict(audit,seat=seat,net_group_weight=group[0]*(1-personal[0]),
                                     personal_weight=personal[0])
            action_counts.setdefault(key,Counter())
            return group, personal, key
        if street!="preflop":
            from .history.postmix67 import mixes
            group, personal, audit = mixes(samples_db,street=street,kind="first" if raises==1 else "reraise",
                active=active,position=positions.get(seat),prior=callers>0,size=size,depth=depth,
                player=identifiers.get(seat))
            key = str((seat,active,callers,raises,size,depth))
            audit_models[key]=audit
            return group, personal, key
        group, personal, audit = response_levels(samples_db,kind="first" if raises<=1 else "reraise",
            active=active,position=positions.get(seat),prior=callers>0,size=size,depth=depth,
            player=identifiers.get(seat))
        key = str((seat,active,callers,raises,size,depth))
        audit_models[key] = {field:audit[field] for field in ("chosen_group","chosen_personal","group","personal")}
        return response_mix(group,cap=.25),response_mix(personal,cap=.25),key

    from .preprior70 import prior as pre_prior
    if baseline73 and street=="preflop":
        # This preflop prior uses ranks and suitedness only. Keep physical
        # cards for sampling, blockers, the postflop model and showdown.
        from .pf_ranges import hand_class
        by_class={}
        representatives={h:by_class.setdefault(hand_class(h),h)
                         for h in (*combos,tuple(state.hero_cards))}
        matchable248 = prebase73.matching_limits248(capacity)
        # Positional keys avoid rebuilding a keyword tuple for every response.
        @lru_cache(maxsize=32768)
        def pre_prior(hand,seat,due,call,minimum,active,callers,raises,facing,total,stack,last,all_in,matchable):
            return prebase73.prior(hand,position=historical[seat],due=due,call=call,minimum=minimum,
                 active=active,callers=callers,raises=raises,facing=facing,total=total,
                 stack=stack,last=last,bb=bb,all_in=all_in,matchable=matchable)
    from .postprior70 import prior as post_prior
    from .river75 import safe_call
    cached_prior = lru_cache(maxsize=8192)(response_prior)

    rules = simulation_rules()
    # Only contribution geometry and flop eligibility determine the layers
    # and rake. Keep the cache local: antes, blind size and rules are fixed.
    @lru_cache(maxsize=2048)
    def layers(items, live, saw_flop):
        final = dict(items)
        pots = layer_pots(antes,final,live,merge=True)
        _, fees = take_rake(pots,board if saw_flop else (),rules,[],big_blind=bb)
        if sum(pot.gross for pot in pots)!=ante_total+sum(final.values()):
            raise ValueError("Pot layers fail chip conservation")
        return pots, fees
    awards = {}
    totals = {choice:[0.,0.,0.] for choice in choices}
    traces = {choice:Counter() for choice in choices}
    branches = Counter()
    response_regimes = Counter()
    continuing_tiers = Counter()
    examples = {}
    classic = replay["game"]=="classic-squid"
    owners = state.squid_owners or ()
    if baseline73 and classic:
        from .participation86 import resolve
        current_round, participation = resolve(state, replay, bound.ledger.dealt, bb)
    else:
        current_round = observed_round(owners, state.squid_remaining, bound.ledger.dealt, bb)
    holders = current_round.holders if current_round else frozenset()
    squid = classic and current_round is not None
    if observe211 is not None and not (baseline73 and classic and not squid and
                                       not refine and callable(observe211)):
        raise ValueError("Only blocked offline simulations support path observation")
    reference = next((choice for choice in choices if choice[0]=="FOLD"),
                     next((choice for choice in choices if choice[0]=="CHECK"),None))
    if reference is None and squid:
        squid = False
    model = SquidContinuations(current_round,squid_weights,hero,reference) if squid and squid_weights is not None else None
    from .dynamic_ev165 import Dynamic
    dynamic = current_round if squid and isinstance(current_round, Dynamic) else None
    pricing = dynamic or holders
    bot171 = baseline73 and jam171.synthetic(replay, dynamic, history_db, profile_snapshot)
    posterior172 = {}
    if bot171 and not simulation127:
        from . import jam172
        posterior172 = jam172.apply(dynamic, positions, tuple(state.visible_cards), route,
                                    range_options, combos, scores, distribution, range_audit)
    responses171 = jam171.Summary(bot171, (s for s in initial["active"]
                                             if s != hero and not initial["remaining"][s]))
    if baseline73:scenarios=base73.Scenarios(choices,hero,bb,holders,squid,dynamic=dynamic)
    card_bits = {card:1 << i for i,card in enumerate(deck)}
    combo_bits = tuple(card_bits[a] | card_bits[b] for a,b in combos)
    upper_index = len(combos)-1
    seat_distributions = [(seat, distribution[seat], distribution[seat][-1] + 0.0)
                          for seat in opponents]
    pair104 = None
    if baseline73 and len(opponents) == 2:
        from .blockers104 import condition
        pair104 = condition(seat_distributions, combos, scores, range_audit)
    random = rng.random
    geometry107 = None
    if baseline73:
        from . import call107
        if call107.closed(initial,hero,choices):
            geometry107 = {}
    if refine and street=="river" and len(opponents)==1 and model is None:
        from .closed71 import closed_river
        other=opponents[0]
        exact=closed_river(choices,initial,wagers,antes,hero,state,ordered,combos,distribution[other],
                            other,rules,bb,classic,squid,pricing,betting_round,call_geometry=geometry107)
        if exact is not None:
            verification155={}
            if baseline73 and (not classic or squid):
                from .offline_review.independent155 import river
                verification155["independent155"]=river(exact,initial,wagers,hero,other,
                    state,combos,distribution[other],ordered,ante_total,bb,pricing if squid else None)
            if baseline73 and classic:
                exact["squid86"] = participation
            if baseline73 and squid:
                from .squid79 import enumerated
                exact["squid79"] = enumerated(current_round,hero,other,exact)
            return dict(status="OFFLINE_CONDITIONAL",recommendation=None,street=street,samples=0,
                        **(call107.report(geometry107,exact["actions"],exact=exact) if geometry107 else {}),
                        **verification155,
                        response_model="closed_river71",history_cutoff=cutoff,ev_reference="FOLD",
                        profile_snapshot=profile_snapshot.metadata() if profile_snapshot else None,
                        ranges=range_audit,history_responses={},history_fallback="No subsequent action",
                        actions=exact.pop("actions"),enumeration=exact,prefix=replay["panel_route"],
                        assumptions=["Heads-up closed river. Weighted opponent range, assumed settlement."])
    schedule = None
    if baseline73 and refine:
        from .adaptive97 import Schedule, DEFAULT_CAP
        if adaptive_cap is None and (not classic or squid):
            from .risk100 import Preview
            prices = sampling76.deep_prices(choices, hero, opponents, initial, wagers, ante_total, bb)
            preview = Preview(choices, prices, scenarios, reference, plan, record, history_db, seed)
            schedule = Schedule(choices, risk=preview if preview.eligible else None)
        else:
            schedule = Schedule(choices, DEFAULT_CAP if adaptive_cap is None else adaptive_cap)
    if grouped:
        # Organize proposal quantiles by visible strength only. A permutation
        # of the physical combinations preserves all of their individual masses.
        order_ids = sorted(range(len(combos)), key=lambda i:scores[combos[i]])
        combos = tuple(combos[i] for i in order_ids)
        combo_bits = tuple(combo_bits[i] for i in order_ids)
        proposals = []
        for seat, cdf, total in seat_distributions:
            weights = [x-(cdf[i-1] if i else 0.) for i,x in enumerate(cdf)]
            proposals.append((seat,tuple(accumulate(weights[i] for i in order_ids)),total))
        counts = Counter()
        stream = sampling76.trajectories(seed, proposals, combos, combo_bits,
                                         state.visible_cards, deck, max_raises, counts, pair104)
        paired = sampling76.Grouped(choices)
    else:
        paired=Paired(choices) if refine else None
    if refine: paired.setup=perf_counter()-started
    limit = schedule.cap if schedule else BATCH*LOOKS if refine else samples
    verify155 = baseline73 and street!="preflop" and (not classic or squid)
    inspected155=set()
    if verify155:
        from .offline_review.independent155 import confirm
    side_audit = None
    if baseline73 and len(opponents)>1:
        from .offline_review.sidepots154 import Tracker
        side_audit = Tracker(choices,hero)
    for draw in range(1,1+limit):
        checkpoint()
        if grouped:
            holes, board, rolls, street_rolls = next(stream)
            holes[hero] = state.hero_cards
            ranks = mask_showdown(board, holes)
        else:
            for attempt in range(2000):
                if pair104 is not None:
                    holes = pair104.draw(random(), random())
                    used = {card for hand in holes.values() for card in hand}
                    break
                used_bits = 0
                collision = False
                holes = {}
                for seat, cumulative, total in seat_distributions:
                    index = bisect_right(cumulative, random()*total, 0, upper_index)
                    bits = combo_bits[index]
                    if used_bits & bits:
                        collision = True
                    # Draw for every seat even after a collision to preserve the seeded stream.
                    used_bits |= bits
                    holes[seat] = combos[index]
                if not collision:
                    used = {card for hand in holes.values() for card in hand}
                    break
            else:
                raise ValueError("Joint range sampling budget exceeded")
            board = (*state.visible_cards,*rng.sample([c for c in deck if c not in used],5-len(state.visible_cards)))
            holes[hero] = state.hero_cards
            ranks = {seat:mask_rank((*board,*hand)) for seat,hand in holes.items()}
            rolls = [rng.random() for _ in range(80)]
            street_rolls=({k:[next_random() for _ in range(9*(max_raises+1))]
                           for k in range(max(3,len(state.visible_cards)+1),6)} if follow else {})
        values = {}
        all_in_branch = None
        for choice in choices:
            if baseline73:likelihood=[1.,1.,1.]
            rolls_iter = iter(rolls)
            def choose(seat,due,call,minimum,active,callers,raises,facing,wager_sum,stacks,*,context,active_seats):
                if choice==passive and seat==hero:
                    next(rolls_iter)
                    return ("FOLD",0) if due else ("CHECK",call)
                policy_stack, option_min = stacks[seat], minimum
                if baseline73 and street!="preflop":
                    policy_stack, option_min = match105.depth(
                        seat,active_seats,context[2],stacks,due,minimum)
                    if policy_stack < stacks[seat]:
                        traces[choice]["effective_postflop_responses105"] += 1
                    if option_min is None:
                        minimum = None
                if not due:
                    if not follow or minimum is None:
                        return "CHECK",call
                    pending,funded,_,_,_=context
                    pot=ante_total+wager_sum
                    if baseline73 and street=="preflop":
                        option=prebase73.plan(holes[seat],position=historical[seat],bb=bb,high=call,
                             matchable=matchable248(seat,active_seats,call),
                             committed=call,stack=stacks[seat],pot=pot,active=active,raises=raises,
                             callers=callers,minimum=minimum,maximum=call+stacks[seat],last=len(pending)==1)
                        if next(rolls_iter)>=option["mass"]["raise"]:return "CHECK",call
                        amount=option["targets"][0]
                        return ("ALL_IN" if amount==call+stacks[seat] else "RAISE"),amount
                    move=opening(state.visible_cards,holes[seat],positions.get(seat),0,call,option_min,
                                 active,callers,raises,None,pot,policy_stack,
                                 len(pending)==1,next(rolls_iter),bb)
                    if policy_stack < stacks[seat]:
                        move=match105.opening_move(move,minimum,call+stacks[seat])
                    progress["current_no_cost"]+=1
                    if move[0]!="CHECK":
                        progress["current_open"]+=1
                        traces[choice]["current_open"]+=1
                    return move
                if seat==hero and legacy:
                    if hero_tier==2 and minimum is not None and due<=wager_sum//3 and next(rolls_iter)<.1:
                        return "RAISE",minimum
                    return ("CALL",call) if due<=max(bb,(wager_sum+ante_total)//3) else ("FOLD",0)
                increase,pot,aggressor = facing or (due,wager_sum,None)
                pot += ante_total
                if pot<bb:
                    pot=bb
                pay = due
                all_in = aggressor is not None and (stacks[aggressor]==0 or pay==stacks[seat])
                pending, funded, _, invested, _ = context
                last = len(pending)==1  # pending is always a subset of funded
                price_pot = ante_total + wager_sum
                facing_price = (increase,pot,aggressor) if facing else None
                raise_target = minimum
                if street!="preflop" and not legacy_postflop:
                    kind = ("deep_all_in" if all_in and pay>=40*bb and pay>=2*pot
                            else "reraise" if raises>1 else "first")
                    terminal172 = (baseline73 and not bot171 and seat != hero and all_in
                                   and option_min is None and policy_stack == pay)
                    if terminal172:
                        traces[choice]["postflop_terminal_price172"] += 1
                    mixture,raise_target = post_prior(state.visible_cards,holes[seat],
                        position=positions.get(seat),due=due,call=call,minimum=option_min,active=active,
                        callers=callers,raises=raises,facing=facing_price,total=price_pot,
                        stack=policy_stack,last=last,bb=bb,terminal172=terminal172)
                    if raise_target is not None and minimum is not None:
                        raise_target=max(minimum,raise_target)
                elif street=="preflop" and not legacy_preflop:
                    if baseline73:
                        matchable = matchable248(seat,active_seats,call-pay)
                        if matchable < stacks[seat]:
                            traces[choice]["effective_stack_responses98"] += 1
                        if matchable == pay:
                            minimum = None
                        kind,mixture,raise_target = pre_prior(representatives[holes[seat]],seat,
                            due,call,minimum,active,callers,raises,facing_price,price_pot,
                            stacks[seat],last,all_in,matchable)
                        if all_in and short_bb(seat,pay,call,minimum,active,callers,raises,
                                              price_pot,last,all_in):
                            changed = short109.defend(holes[seat],mixture)
                            if changed!=mixture:
                                traces[choice]["short109_adjusted"] += 1
                            mixture = changed
                    else:
                        kind,mixture,raise_target = pre_prior(holes[seat],
                            position=positions.get(seat),due=due,call=call,minimum=minimum,active=active,
                            callers=callers,raises=raises,facing=facing_price,total=price_pot,
                            stack=stacks[seat],last=last,bb=bb,all_in=all_in)
                else:
                    tier = hero_tier if seat==hero else scores[holes[seat]]
                    effective = min(stacks[aggressor]+pay,stacks[seat]) if aggressor is not None else stacks[seat]
                    kind,mixture = cached_prior(tier,pay=pay,effective=effective,increase=increase,pot=pot,
                        stack=stacks[seat],all_in=all_in,raises=raises,active=active,
                        position=positions.get(seat),bb=bb)
                if seat!=hero:
                    response_regimes[kind] += 1
                evidence148=None
                jam_band = None
                direct = (baseline73 and seat != hero and aggressor is not None
                          and stacks[aggressor] == 0 and increase > 0 and raises > 0)
                bot_response = direct and bot171 and minimum is None
                if bot_response:
                    inputs = (holes[seat],tuple(state.visible_cards),stacks[seat],bb,
                              positions.get(seat),pay,price_pot,raises,
                              0 if seat in holders else dynamic.missing)
                    if seat in posterior172:
                        probability = jam172.probability(posterior172[seat][holes[seat]], *inputs)
                        traces[choice]["public_prefix172"] += 1
                    else:
                        probability = jam171.bot_probability(*inputs)
                    mixture = 1.-probability, probability, 0.
                    traces[choice]["synthetic_jam171"] += 1
                elif direct and jam_indexes and call == context[4]:
                    jam_band = jam171.band(pay, price_pot, pot, bb, callers>0)

                # A side-pot increase above this seat's limit is not a small raise to this seat.
                if jam_band in jam_indexes or (
                        seat!=hero and samples_db and facing and increase>0 and raises and kind!="deep_all_in"
                        and (not baseline73 or not all_in)
                        and (street=="preflop" or (not all_in and pay<stacks[seat]
                             and minimum is not None and minimum<call+stacks[seat]-pay))):
                    effective = min(stacks[aggressor]+pay,stacks[seat]) if aggressor is not None else stacks[seat]
                    size,depth = bands(increase,pot,max(0,effective-pay),bb)
                    key = (seat,active,min(2,callers),raises,size,depth)
                    if jam_band is not None:
                        key = (*key, jam_band)
                    group,personal,name = response_mix_for(*key)
                    audit_uses[name] += 1
                    if baseline73:
                        action_counts[name][choice] += 1
                    prior148=mixture
                    peers148=shrunk_response(mixture,group)
                    mixture=shrunk_response(peers148,personal)
                    if baseline73 and (group[0] or personal[0]):
                        evidence148=(name,prior148[0],peers148[0],mixture[0])
                if simulation127 and seat!=hero:
                    factor = 1.
                    if street=="preflop" and aggressor is not None and stacks[aggressor]==0:
                        factor *= simulation127.get("jam_odds",1.)
                    if squid and "squid_odds" in simulation127:
                        from .squid131 import pressure
                        if dynamic:
                            if dynamic.round.remaining <= 2 and seat not in holders and not dynamic.forced:
                                factor *= simulation127["squid_odds"]
                        else:
                            factor *= pressure(holders,seat,simulation127["squid_odds"])
                    if factor!=1:
                        mixture = tilt(mixture,factor)
                        traces[choice]["experiment127_adjustments"] += 1
                if (street=="river" and not legacy_postflop and mixture[0] and not bot_response
                        and safe_call(state.visible_cards, holes[seat], seat, pay, invested,
                                      active_seats, ante_total, bb, ordered, last,
                                      squid_holders=pricing if squid and model is None else None)):
                    # Remove only fold mass. Keep legal raises, even after a profile update.
                    mixture = (0., 1.-mixture[2], mixture[2])
                fold, call_probability, raise_probability = mixture
                if street=="preflop" and not legacy_preflop and holes[seat][0][0]==holes[seat][1][0]=="A":
                    call_probability += fold
                    fold = 0.
                roll = next(rolls_iter)
                if evidence148:
                    key148,a148,b148,c148=evidence148
                    impact148.measure(effects148,key148,choice,a148,b148,c148,roll)
                if baseline73 and seat!=hero:
                    base73.adjust(likelihood,fold,roll<fold)
                if roll<fold:
                    return "FOLD",0
                if minimum is not None and roll>=fold+call_probability:
                    return ("ALL_IN" if raise_target==call+stacks[seat]-pay and not legacy else "RAISE"),raise_target
                return "CALL",call
            active, final, actions, capped, refund = betting_round(initial,wagers,check if choice==passive else choice,choose,
                                                                  max_raises=max_raises,contextual=True,include_active=True)
            if choice[0]=="ALL_IN":
                if baseline73 and choice[1] > initial["high"]:
                    responses171.observe(actions)
                for seat in active-{hero}:
                    continuing_tiers[seat,scores[holes[seat]]] += 1
                all_in_branch = ("all_fold" if active=={hero} else "called"
                                 if any(s!=hero and k=="CALL" for s,k,t in actions[1:]) else "other")
            saw_flop=street!="preflop" or len(active)>1
            later=()
            if street_rolls and len(active)>1:
                active,final,later,cut,returned=continue_streets(active,final,order=ordered,
                    capacity=capacity,positions=positions,board=board,shown=len(state.visible_cards),
                    holes=holes,ante=ante_total,bb=bb,rolls=street_rolls,play=betting_round,max_raises=max_raises,
                    no_invest=hero if choice==passive else None,
                    squid_holders=pricing if squid and model is None else None,
                    unified_response=baseline73)
                capped+=cut
                refund+=returned
                for count,events in later:
                    name="flop" if count==3 else "turn" if count==4 else "river"
                    progress[name+"_paths"]+=1
                    traces[choice][name+"_paths"]+=1
                    if any(k in ("BET","ALL_IN","RAISE") for _,k,_ in events):
                        progress[name+"_bet_paths"]+=1
                        traces[choice][name+"_bet_paths"]+=1
            if choice==passive and final[hero]!=wagers[hero]:
                raise ArithmeticError("Passive check spent chips")
            pots, fees = layers(tuple(final.items()),frozenset(active),saw_flop)
            if side_audit is not None and len(pots)>1:
                side_audit.observe(choice,draw,pots,fees,later,refund)
            if draw==1 and geometry107 is not None and choice[0]=="CALL":
                geometry107 = call107.capture(hero,pots,fees,final[hero]-wagers[hero],refund)
            value = payout(pots,fees,ranks,state.dealer,hero,clockwise_order=ordered)-final[hero]+wagers[hero]
            if squid or baseline73:
                winners = pot_winners(pots[0],ranks)
            if model:
                benefit = model.observe(choice,winners)
            elif squid:
                # Only the main-pot winner can change the round, and every
                # split is equivalent. Compute each unique transition once.
                winner = winners[0] if len(winners)==1 else None
                if winner not in awards:
                    awards[winner] = (dynamic.bonus(winners, hero) if dynamic else
                                      round_value(holders,pots[0].eligible,ranks,hero,big_blind=bb))
                benefit = awards[winner]
            else:
                benefit = 0.
            if baseline73:
                if verify155 and (draw==1 or len(pots)>1 and (choice,True) not in inspected155):
                    confirm(hero=hero,initial=initial,wagers=wagers,actions=actions,later=later,
                            board=board,holes=holes,order=ordered,ante=ante_total,bb=bb,
                            holders=pricing if squid else None,active=active,final=final,refund=refund,
                            pots=pots,fees=fees,winners=winners,value=value,benefit=benefit)
                    inspected155.add((choice,len(pots)>1))
                scenarios.observe(choice,value,winners,likelihood)
                if observe211 is not None:
                    observe211(choice, value, tuple(winners))
            values[choice] = (value,benefit)
            traces[choice].update({"budget_suppressed_raise_opportunities":capped,
                                   "refund_chips": refund,"side_pot_paths": int(len(pots)>1),
                                   "opponent_reraise_paths":int(any(s!=hero and k in {"RAISE","ALL_IN"} for s,k,t in actions[1:]))})
            if choice not in examples or len(actions)>len(examples[choice]):
                examples[choice] = actions
        baseline = values.get(reference,(0.,0.))
        for choice,(chip,squid_value) in values.items():
            chip_delta, squid_delta = chip-baseline[0],squid_value-baseline[1]
            if choice[0]=="ALL_IN":
                branches[all_in_branch,"count"] += 1
                branches[all_in_branch,"chip"] += chip_delta
                branches[all_in_branch,"squid"] += squid_delta
            totals[choice][0] += chip_delta
            totals[choice][1] += squid_delta
            totals[choice][2] += (chip_delta+squid_delta)**2
        if paired is not None:
            if grouped:
                paired.add([sum(values[k])-sum(baseline) for k in choices])
            else:
                paired.add([sum(values[k]) for k in choices])
            if schedule and draw == schedule.next:
                report = schedule.inspect(paired, totals, not classic or squid)
                if schedule.next is None:
                    samples = draw
                    break
            elif refine and not schedule and draw%BATCH==0:
                report=paired.inspect(totals,perf_counter()-started,not classic or squid)
                if report["reason"]!="continue":
                    samples=draw
                    break
    if fixed_risk:
        report = paired.inspect(totals,0.,not classic or squid,fixed=True)
    def row(choice):
        value = means(totals[choice],samples)
        if grouped:
            value["mc95"] = paired.margin(choices.index(choice))
        if model:
            value["squid"]=model.summary(choice,samples)
        if classic and not squid:
            value.update(squid_ev=None,total_ev=None,chip_mc95=value.pop("mc95"))
        return dict(action=choice[0],target=choice[1],**value,trace=dict(traces[choice]),
                    example=examples[choice])
    for key, audit in audit_models.items():
        audit["simulated_uses"] = audit_uses[key]
    rows=list(map(row,choices))
    if passive:
        index=choices.index(check)
        normal=rows[index]
        free=rows.pop()
        use_free=normal["total_ev"] is not None and free["total_ev"]>normal["total_ev"]
        progress["check_comparison"]=dict(normal=normal["total_ev"],no_invest=free["total_ev"],
                                           selected="no_invest" if use_free else "normal")
        if use_free:
            rows[index]=dict(free,action="CHECK")
        if not schedule and (refine or fixed_risk):
            report["plans"]=choices
    if baseline73:
        plans=[(r['action'],r['target']) for r in rows]
        if passive and use_free:plans[index]=passive
        audit73=base73.policy(rows,scenarios,plans,reference,plan,record,history_db,seed,
                              pairing=report if refine or fixed_risk else None,
                              deep_prices=sampling76.deep_prices(plans,hero,opponents,initial,
                                                                 wagers,ante_total,bb))
        if classic:
            audit73["squid86"] = participation
        if squid:
            from .squid79 import summarize
            audit73["squid79"] = summarize(current_round,hero,rows,plans,reference,
                                             scenarios.main_outcomes,samples,payoff=audit73["payoff"])
        if side_audit is not None:
            audit73["sidepots154"]=side_audit.finish(plans,samples)
        audit73["calibration77"] = _calibration_summary(
            audit_models,action_counts,plans,response_regimes,street,cutoff,bool(history_db),
            samples_db,evidence,{identifiers.get(s) for s in opponents}-{None})
        impact148.bind(audit_models,effects148)
        audit73["jam171"] = responses171.report()
        audit73["jam172"] = dict(conditioned_seats=sorted(posterior172),
            response="public_prefix" if bot171 else "effective_all_in_price",
            postflop_history="no_certified_all_in_data" if street!="preflop" else None)
        if street=="preflop":
            from .sizing76 import diagnostic
            audit73["diagnostic76"] = diagnostic(plan, rows, audit73["level"])
        if grouped:
            audit73["sampling"] = dict(method="randomized_latin_hypercube",groups=paired.n,
                                       group_size=sampling76.GROUP,**counts)
            if schedule:
                audit73["sampling"]["adaptive97"] = {k:v for k,v in report["adaptive97"].items()
                                                       if k!="comparisons"}
    post_used = street!="preflop" and any(v["chosen_group"] for v in audit_models.values())
    return dict(status="OFFLINE_CONDITIONAL",recommendation=None,street=street,samples=samples,
                **(call107.report(geometry107,rows,baseline=audit73,samples=samples) if geometry107 else {}),
                **({"independent155":dict(scope="sampled",verified=True,paths=len(inspected155),
                                           side=sum(side for _,side in inspected155))}
                   if verify155 else {}),
                **({"baseline":audit73} if baseline73 else {}),
                **({"paired71":report} if refine or fixed_risk else {}),
                response_model="legacy" if legacy else "postflop_v72" if follow else "contextual_v70",
                **({"future72":dict(progress,street=street)} if follow else {}),
                ev_reference=reference[0] if reference else "decision point",
                history_cutoff=cutoff, profile_snapshot=profile_snapshot.metadata() if profile_snapshot else None,
                history_responses=audit_models, ranges=range_audit,
                history_fallback=("Postflop response: generic; prior street profiles may adjust range"
                    if street!="preflop" and not post_used else
                    "Response groups: " + ", ".join(sorted({str(a["chosen_group"] or "generic")
                                                          for a in audit_models.values()}))
                    if audit_models else "Response: generic (no eligible response opportunity)"),
                postflop_response="legacy" if legacy_postflop else "v70_board_price",
                response_regimes=dict(response_regimes),
                deep_all_in_fallback=("Public synthetic bot policy" if bot171 else
                                      "Conditional prior unless certified preflop all-in evidence qualifies"),
                all_in_continuing_tiers={str(k):v for k,v in continuing_tiers.items()},
                all_in_branches={name:dict(count=branches[name,"count"],chip_ev_contribution=branches[name,"chip"]/samples,
                    squid_ev_contribution=(branches[name,"squid"]/samples if squid or not classic else None))
                    for name in ("all_fold","called","other")},
                prefix=replay["panel_route"], actions=rows,
                **({"squid":model.info} if model else {}),
                assumptions=[
                    ("Current and subsequent postflop streets use conditional responses through the river"
                     if follow else "Future streets check down; opponents check when not facing a wager"),
                    ("Legacy follow-up: one third pot or one big blind" if legacy else
                     "Follow-up Hero uses current-street hand and price prior, without opponent profiles"),
                    ("Preflop v55 hand classes, position, live price and reopening. AA always continues."
                     if street=="preflop" and not legacy_preflop else "v55 contextual raises, private trips score restored; low-cost flop/turn fold smoothing. Uncalibrated."
                     if street!="preflop" and not legacy_postflop else "Minimum raise or short all-in; at the cap raise probability becomes call probability"),
                    "Assumed rake 3%, cap 3 BB, floor and contested pots after flop",
                    ("Postflop strength/price prior with bounded same-street response frequencies. Not calibrated."
                     if post_used else "Postflop responses use a generic strength/price prior; no calibrated postflop response sample"),
                    (model.info["assumption"] if model else participation["detail"] if dynamic else "Classic squid: sole main pot winner acquires a squid if not already held; remaining nonholders have equal future payer odds"
                     if squid else "Classic squid: missing settlement inputs; combined EV unknown"
                     if classic else "Standard game: no squid transfers")],
                max_additional_raises=max_raises)
