"""Bind candidate analysis to one replay frame and check its evidence."""

from dataclasses import dataclass, replace
from copy import deepcopy
from fractions import Fraction
from bisect import bisect_left
from random import Random

from ..poker_math.ledger import Action, build_ledger
from ..poker_math.settlement import ExtraAccount, ExtraEntry, ScenarioRules, settle
from ..poker_math.value import Branch, incremental_ev
from ..poker_math.cards import DECK, best_rank
from .decision_inputs import CONFIDENCE, STREETS, DecisionInputs, select_inputs
from .ranges import RouteAction, estimate_ranges, ledger_route


FRESH_NS = 8_000_000_000
REQUIRED = ("table_id", "dealer", "hero.1", "hero.2", "pot.total",
            *(f"board.{seat}" for seat in range(1, 6)))


@dataclass(frozen=True, slots=True)
class Review:
    reason: str
    candidates: tuple = ()
    scenarios: tuple = ()
    ledger: tuple = ()
    references: tuple = ()
    inputs: DecisionInputs | None = None
    missing: tuple = ()
    conflicts: tuple = ()
    provisional: tuple = ()
    price: tuple = ()
    route: tuple = ()
    ranges: tuple = ()


def decision_prefix(data):
    """An untagged legacy list is a user-attested current prefix."""
    rows = data["actions"]
    tagged = [row.get("frame") for row in rows]
    if any(frame is not None for frame in tagged):
        if any(type(frame) is not int or frame < 0 for frame in tagged) or tagged != sorted(tagged):
            raise ValueError("A tracked action log requires ordered frame numbers on every action.")
        rows = [row for row in rows if row["frame"] <= data["frame"]]
    known = tuple(Action(**{k: v for k, v in row.items() if k != "frame"})
                  for row in rows if row["kind"] != "unknown")
    unknown = tuple(RouteAction(row["street"], row.get("seat"), "unknown", sequence=i,
                                evidence=str(row.get("frame", "bound prefix")))
                    for i, row in enumerate(rows, 1) if row["kind"] == "unknown")
    evidence = tuple((i, str(row.get("frame", "bound ledger")))
                     for i, row in enumerate(rows, 1) if row["kind"] != "unknown")
    return known, unknown, evidence


def automatic_candidates(data, state, ledger, ranges, cost):
    """Aggregate showdown outcomes for a heads-up call or an explicitly assumed checkdown."""
    opponents = set(ledger.active)-{data["hero_seat"]}
    if len(opponents) != 1 or state.street != "river" and not data.get("assume_checkdown"):
        return None
    opponent, = opponents
    if not ranges.get(opponent) or not data.get("extras"):
        return None
    hero = data["hero_seat"]
    board = tuple(state.visible_cards)
    hole = tuple(state.hero_cards)
    distribution = ranges[opponent]
    if len(board) == 5:
        deals = ((holding, board, probability) for holding, probability in distribution.items())
    else:
        # Fixed draws from the current posterior. No actual later board is read.
        rng = Random(87219)
        holdings = tuple(distribution)
        cumulative, total = [], 0.0
        for weight in distribution.values():
            total += float(weight)
            cumulative.append(total)
        deals = []
        for _ in range(256):
            holding = holdings[min(len(holdings)-1, bisect_left(cumulative, rng.random()*total))]
            available = [card for card in DECK if card not in board+hole+holding]
            deals.append((holding, board+tuple(rng.sample(available, 5-len(board))), Fraction(1, 256)))
    grouped = {}
    fixed_hero_rank = best_rank(board+hole) if len(board) == 5 else None
    for holding, runout, probability in deals:
        hero_rank = fixed_hero_rank if fixed_hero_rank is not None else best_rank(runout+hole)
        rank = best_rank(runout+holding)
        outcome = "win" if hero_rank > rank else "lose" if hero_rank < rank else "tie"
        sample, sample_board, total = grouped.get(outcome, (holding, runout, 0))
        grouped[outcome] = sample, sample_board, total+probability
    kind = "call" if cost else "check"
    move = Action(state.street, hero, "wager", cost, "incremental") if cost else Action(state.street, hero, "check")
    return {
        kind: [{"label": outcome, "weight": weight, "board": list(runout),
                  "holes": {hero: list(hole), opponent: list(sample)}, "extras": data["extras"],
                  "actions": [{"street": move.street, "seat": move.seat, "kind": move.kind,
                               "amount": move.amount, "semantics": move.semantics}]}
                 for outcome, (sample, runout, weight) in grouped.items()],
        "fold": [{"label": "fold", "weight": 1, "board": list(board), "holes": {hero: list(hole)},
                  "extras": data["extras"], "actions": [{"street": state.street, "seat": hero, "kind": "fold"}]}],
    }


def with_history(data, rows, directory):
    """Reweight only explicitly mapped VPIP/PFR event branches in a bound scenario."""
    if data is None or "history_calibration" not in data:
        return data, ()
    spec = data["history_calibration"]
    seat, small, big, mode = (spec[k] for k in ("seat", "sb", "bb", "mode"))
    if type(seat) is not int or not 1 <= seat <= 9 or seat == data["hero_seat"]:
        raise ValueError("History calibration requires an opponent seat.")
    identity = rows[seat-1]
    profile = directory.profiles.get((identity.player, small, big, mode))
    metric = spec["metric"].lower()
    if metric not in {"vpip", "pfr"} or small <= 0 or big <= small or not mode:
        raise ValueError("Choose a VPIP/PFR history group with explicit blinds and mode.")
    if profile is None or profile[f"{metric}_opportunities"] < max(1, spec.get("minimum_opportunities", 20)):
        return data, ()
    opportunities = profile[f"{metric}_opportunities"]
    # Add one prior observation per outcome to retain both scenario branches.
    rate = Fraction(profile[f"{metric}_numerator"]+1, opportunities+2)
    calibrated = deepcopy(data)
    classifications = spec["candidates"]
    if not classifications:
        raise ValueError("History calibration needs candidate branch mappings.")
    for action, mapping in classifications.items():
        branches = calibrated["candidates"][action]
        if (len(set(branch["label"] for branch in branches)) != len(branches)
                or set(mapping) != {branch["label"] for branch in branches}
                or set(mapping.values()) != {"yes", "no"}):
            raise ValueError("Label every branch as a positive or negative observation of the selected metric.")
        weights = {branch["label"]: Fraction(branch["weight"]) for branch in branches}
        if any(weight <= 0 for weight in weights.values()):
            raise ValueError("Calibrated branch weights must be positive.")
        for branch in branches:
            label = branch["label"]
            side = mapping[label]
            group = sum(weight for name, weight in weights.items() if mapping[name] == side)
            branch["weight"] = str((rate if side == "yes" else 1-rate)*weights[label]/group)
    return calibrated, ({"seat": seat, "player": identity.name, "metric": metric.upper(),
                         "samples": opportunities, "sb": small, "bb": big, "mode": mode},)


def street_amounts(ledger, street):
    amounts = dict.fromkeys(range(1, 10), 0)
    for entry in ledger.entries:
        if entry.street == street:
            if entry.kind in {"blind", "wager"}:
                amounts[entry.seat] += entry.amount
            elif entry.kind == "refund":
                amounts[entry.seat] -= entry.amount
    return amounts


def align_current_wagers(prefix, ledger, street, readings, pot):
    prior = street_amounts(ledger, street)
    recorded_pot = (sum(ledger.balances("ante", "blind", "wager").values())
                    - sum(ledger.balances("refund").values()))
    if pot != recorded_pot + sum(value-prior[seat] for seat, value in readings.items()):
        return None
    revised = list(prefix)
    for seat, value in readings.items():
        delta = value-prior[seat]
        if not delta:
            continue
        last = next((i for i in range(len(prefix)-1, -1, -1)
                     if prefix[i].seat == seat and prefix[i].street == street), None)
        if last is None or prefix[last].kind != "wager" or prefix[last].amount+delta <= 0:
            return None
        revised[last] = replace(prefix[last], amount=prefix[last].amount+delta)
    return tuple(revised)


def condition_first_raise(branches, future_routes, route, big_blind, priors, hero):
    """Calibrate one opponent's first response while preserving weights within each outcome."""
    raises = [index for index, action in enumerate(route) if action.kind == "raise"]
    if len(raises) != 1 or any(action.street != "preflop" or action.kind == "unknown" for action in route):
        return branches, None
    opening = raises[0]
    limpers = {action.seat for action in route[:opening] if action.kind == "call"}
    acted = {route[opening].seat, *(action.seat for action in route[opening+1:])}
    applicable = []
    for seat, prior in (priors or {}).items():
        if not prior or seat == hero or seat in acted:
            continue
        role = "limper" if seat in limpers else "big_blind" if seat == big_blind else None
        rows = prior.get("first_raise", {}).get(role, ())
        if len(rows) < 12:
            continue
        decisions = []
        for future in future_routes:
            response = None
            for action in future:
                if action.street != "preflop":
                    break
                if action.seat == seat and action.kind in {"fold", "call", "raise"}:
                    response = action.kind == "fold"
                    break
                if action.kind == "raise":
                    break
            decisions.append(response)
        if set(decisions) == {False, True}:
            applicable.append((seat, role, rows, decisions))
    if len(applicable) != 1:
        return branches, None
    seat, role, rows, decisions = applicable[0]
    hits = sum(kind == "fold" for _, _, kind in rows)
    probability = Fraction(hits+4, len(rows)+8)
    totals = {side: sum(branch.weight for branch, fold in zip(branches, decisions) if fold == side)
              for side in (False, True)}
    if min(totals.values()) <= 0:
        return branches, None
    adjusted = [replace(branch, weight=branch.weight/totals[fold]*(probability if fold else 1-probability))
                for branch, fold in zip(branches, decisions)]
    return adjusted, {"seat": seat, "metric": "FIRST_RAISE_FOLD", "role": role,
                      "samples": len(rows), "hits": hits, "weight": probability,
                      "evidence_hands": tuple(row[0] for row in rows)}


def analyze(data, verified_state, inputs, priors=None):
    stacks = {int(seat): value for seat, value in data["stacks"].items()}
    blinds = data["small_blind"], data["big_blind"]
    hero = data["hero_seat"]
    prefix, unknown, evidence = decision_prefix(data)
    if any(action.street not in STREETS.values() or
           tuple(STREETS.values()).index(action.street) > tuple(STREETS.values()).index(verified_state.street)
           for action in (*prefix, *unknown)):
        return Review("ledger_contains_future_street")
    ledger = build_ledger(stacks, *blinds, prefix)
    if ledger.unresolved != ("action_not_closed",):
        return Review("ledger_unconfirmed")
    options = data.get("candidates", {})
    if hero not in ledger.active or options and len(options) < 2:
        return Review("hero_or_candidate_set_unconfirmed")
    required_stacks = tuple(f"seat.{seat}.stack" for seat in ledger.active
                            if verified_state.table_id != "SYNTHETIC")
    required_bets = tuple(f"seat.{seat}.bet" for seat in sorted(stacks))
    squid_context = data.get("squid_context", {})
    squid_keys = tuple(squid_context)
    if any(key not in inputs.fields or not key.startswith("squid.") for key in squid_keys):
        return Review("invalid_squid_context")
    squid_seen = any(item.value == "present" or key == "squid.remaining" and type(item.value) is int
                     and item.value > 0 for key, item in inputs.fields.items() if key.startswith("squid."))
    squid_modeled = any(account["kind"] == "squid" and account["status"] == "known"
                        for branches in options.values() for branch in branches for account in branch.get("extras", ()))
    if (squid_seen or squid_modeled) and not squid_keys:
        return Review("squid_context_unconfirmed", missing=("squid.rule_context",))
    required = required_bets+required_stacks+squid_keys
    conflicts = tuple(key for key in required if inputs.fields[key].status == "conflict")
    missing = tuple(key for key in required if inputs.fields[key].status == "unknown")
    if any(key.endswith(".bet") for key in missing):
        missing += ("call_cost",)
    if missing or conflicts:
        return Review("amount_unconfirmed" if missing else "readings_conflict", missing=missing,
                      conflicts=conflicts)
    conflicts = tuple(key for key in squid_keys if inputs.value(key) != squid_context[key])
    if conflicts:
        return Review("squid_context_conflict", conflicts=conflicts)
    observed = {seat: inputs.value(f"seat.{seat}.bet") for seat in sorted(stacks)}
    outside = tuple(f"seat.{seat}.bet" for seat in range(1, 10) if seat not in stacks
                    and inputs.value(f"seat.{seat}.bet") not in (None, 0))
    if outside:
        return Review("ledger_roster_conflict", conflicts=outside)
    if any(type(value) is not int or value < 0 for value in observed.values()):
        return Review("invalid_wager")
    old = street_amounts(ledger, verified_state.street)
    original_call = max(old.values())-old[hero]
    new_prefix = align_current_wagers(prefix, ledger, verified_state.street, observed, verified_state.pot)
    if new_prefix is None:
        return Review("ledger_frame_mismatch", conflicts=("pot.total", *required_bets))
    if new_prefix != prefix:
        try:
            ledger = build_ledger(stacks, *blinds, new_prefix)
        except ValueError:
            return Review("current_wagers_conflict_with_action_order", conflicts=required_bets)
        evidence = tuple((sequence, str(inputs.frame) if original != revised else frame)
                         for (sequence, frame), original, revised in zip(evidence, prefix, new_prefix))
        prefix = new_prefix
    pot = sum(ledger.balances("ante", "blind", "wager").values())-sum(ledger.balances("refund").values())
    street_amount = street_amounts(ledger, verified_state.street)
    if (pot != verified_state.pot or any(street_amount[seat] != amount for seat, amount in observed.items())
            or ledger.unresolved != ("action_not_closed",)
            or ledger.entries[-1].street != verified_state.street):
        return Review("ledger_frame_mismatch", conflicts=("pot.total", *required_bets))
    available = {seat: stacks[seat] - sum(entry.amount for entry in ledger.entries if entry.seat == seat
                                          and entry.kind in {"ante", "blind", "wager"})
                 + sum(entry.amount for entry in ledger.entries if entry.seat == seat and entry.kind == "refund")
                 for seat in ledger.active}
    if verified_state.table_id != "SYNTHETIC":
        for seat, amount in available.items():
            observed = inputs.value(f"seat.{seat}.stack")
            if observed != amount:
                return Review(f"ledger_stack_mismatch seat.{seat}.stack", conflicts=(f"seat.{seat}.stack",))
    cost = min(available[hero], max(street_amount.values())-street_amount[hero])
    base = (("current_entries", ledger.entries), ("pot", pot), ("call_cost", cost))
    observed_route = ledger_route(ledger.entries, evidence)
    route = tuple(sorted((*observed_route, *unknown), key=lambda row: row.sequence))
    auto = data.get("range_model", True)
    weights, reports = {}, ()
    opponents = set(ledger.active)-{hero}
    if auto:
        support = None
        if options:
            support = {seat: set() for seat in opponents}
            for branches in options.values():
                for branch in branches:
                    if branch.get("showdown_observed") or branch.get("hypothetical") is not True:
                        return Review("observed_showdown_is_not_a_range_hypothesis", ledger=base, route=route)
                    for seat, holding in branch["holes"].items():
                        if int(seat) in support:
                            support[int(seat)].add(tuple(sorted(holding)))
        weights, reports = estimate_ranges(verified_state.hero_cards, verified_state.visible_cards,
                                           sorted(opponents), route, priors, support)
    generated = not options
    if generated:
        options = automatic_candidates(data, verified_state, ledger, weights, cost)
    if not options:
        return Review("range_estimated_ev_assumptions_missing", ledger=base, route=route, ranges=reports,
                      missing=("candidate_runouts_or_settlement",))
    if generated:
        assumption = ("exact enumeration on the visible river" if verified_state.street == "river"
                      else "256 fixed-seed hypothetical checkdowns; no additional wagers")
        base += (("range_ev_assumption", assumption),)
    matrix = []
    rankings = []
    details = {}
    references = {}
    for policy in data["policies"]:
        rules = ScenarioRules(**policy)
        if any(label == rules.label for label, _ in matrix):
            raise ValueError("Scenario policy labels must be unique.")
        rows = []
        for label, alternatives in options.items():
            first_actions = {Action(**item["actions"][0]) for item in alternatives if item["actions"]}
            if len(first_actions) != 1 or any(not item["actions"] for item in alternatives):
                raise ValueError("Branches for a candidate must share the same first action.")
            move, = first_actions
            if move.seat != hero or move.street != verified_state.street:
                raise ValueError("Each branch must begin with the reviewed hero action.")
            replace_call = (move.kind == "wager" and move.semantics == "incremental"
                            and move.amount == original_call and cost > 0)
            if replace_call:
                move = replace(move, amount=cost)
            if move.kind == "wager" and (cost <= 0 or move.semantics != "incremental" or move.amount != cost):
                return Review("raise_or_bet_legality_unconfirmed", ledger=base)
            if move.kind == "check" and cost:
                return Review("check_unavailable_while_facing_wager", ledger=base)
            branches = []
            branch_details = []
            future_routes = []
            for item in alternatives:
                future = tuple(Action(**action) for action in item["actions"])
                if replace_call:
                    future = (move, *future[1:])
                full = build_ledger(stacks, *blinds, prefix+future, closed=True)
                if item["board"][:len(verified_state.visible_cards)] != list(verified_state.visible_cards):
                    raise ValueError("Branch board conflicts with the visible board.")
                holes = {int(seat): cards for seat, cards in item["holes"].items()}
                if set(holes[hero]) != set(verified_state.hero_cards):
                    raise ValueError("Branch hero cards conflict with the frame.")
                extras = tuple(
                    ExtraAccount(kind=account["kind"], status=account["status"],
                                 evidence=account.get("evidence"),
                                 entries=tuple(ExtraEntry(**entry) for entry in account.get("entries", [])))
                    for account in item.get("extras", [])
                )
                result = settle(full, board=tuple(item["board"]), holes=holes, button=verified_state.dealer,
                                rules=rules, extras=extras)
                weight = Fraction(item.get("weight", 1))
                if auto and not generated:
                    # Supplied weights describe the hypothetical runout/response. The observed route supplies
                    # the relative likelihood of each modeled opponent holding.
                    for seat, holding in holes.items():
                        if seat in weights:
                            weight *= weights[seat][tuple(sorted(holding))]
                branches.append(Branch(item["label"], weight, full, result, len(ledger.entries)))
                branch_details.append((item["label"], full.entries[len(ledger.entries):], result))
                if verified_state.street == "preflop" and priors:
                    future_routes.append(ledger_route(full.entries)[len(observed_route):])
            if verified_state.street == "preflop":
                branches, reference = condition_first_raise(branches, future_routes, route, blinds[1], priors, hero)
                if reference:
                    seat = reference["seat"]
                    references[seat, label] = {**reference, "candidate": label,
                                               "player": inputs.identities[seat-1].name}
            value = incremental_ev(label, hero, branches)
            rows.append((move, value))
            details[(rules.label, label)] = tuple(branch_details)
        matrix.append((rules.label, tuple(rows)))
        rows = [row for _, row in rows]
        if all(row.net_ev is not None and not row.unresolved for row in rows):
            rankings.append(tuple(tuple(sorted(row.action for row in rows if row.net_ev == ev))
                                  for ev in sorted({row.net_ev for row in rows}, reverse=True)))
    base += (("branch_ledgers", tuple((policy, action, rows) for (policy, action), rows in details.items())),)
    if not matrix or len(rankings) != len(matrix):
        issues = sorted({issue for _, rows in matrix for _, row in rows for issue in row.unresolved})
        suffix = ": " + ", ".join(issues) if issues else ""
        return Review("rules_or_inputs_unresolved" + suffix, scenarios=tuple(matrix), ledger=base,
                      route=route, ranges=reports, references=tuple(references.values()))
    if len(set(rankings)) != 1:
        return Review("candidate_order_changes_across_rules", scenarios=tuple(matrix), ledger=base,
                      route=route, ranges=reports, references=tuple(references.values()))
    return Review("offline_hypotheses", rankings[0], tuple(matrix), base, route=route, ranges=reports,
                  references=tuple(references.values()))


def review_frame(observation, state, scenario, *, source_hash, index, received_ns, now_ns, inputs=None, priors=None):
    selected = inputs or select_inputs(observation, state)
    result = assess_frame(observation, state, scenario, source_hash=source_hash, index=index,
                          received_ns=received_ns, now_ns=now_ns, inputs=selected, priors=priors)
    if result.conflicts:
        selected = replace(selected, fields={key: replace(item, status="conflict", value=None)
                                              if key in result.conflicts else item
                                              for key, item in selected.fields.items()})
    provisional = ()
    if result.scenarios and scenario:
        used = set(REQUIRED) | {"hero.to_act", *scenario.get("squid_context", ())}
        used.update(f"seat.{seat}.bet" for seat in scenario["stacks"])
        if any(selected.fields[key].source == "visible_digits" for key in used):
            used.add("pot.collected")
        if selected.value("table_id") != "SYNTHETIC":
            current = dict(result.ledger).get("current_entries", ())
            folded = {entry.seat for entry in current if entry.kind == "fold"}
            used.update(f"seat.{seat}.stack" for seat in scenario["stacks"] if int(seat) not in folded)
        provisional = tuple(key for key, item in selected.fields.items()
                            if key in used and item.status == "provisional")
    price = ()
    if (observation.status == "ok" and state.evidence == observation.frame_id and now_ns < received_ns+FRESH_NS
            and state.status in {"ok", "amount_unconfirmed", "key_field_unconfirmed", "awaiting_confirmation"}
            and result.reason not in {"wrong_table", "table_state_conflict", "scenario_not_bound_to_current_frame"}):
        price, price_fields = visible_price(observation, selected, scenario["hero_seat"] if scenario else 1)
        current_call = dict(price).get("call_cost")
        ledger_call = dict(result.ledger).get("call_cost")
        if current_call is not None and ledger_call is not None and current_call != ledger_call:
            return Review("ledger_wagers_conflict", inputs=selected, conflicts=("call_cost",))
        provisional = tuple(dict.fromkeys((*provisional, *price_fields)))
    missing = tuple(key for key in result.missing if key != "call_cost" or not price)
    return replace(result, inputs=selected, provisional=provisional, price=price, missing=missing)


def visible_price(observation, inputs, hero):
    """Immediate price on a reconciled frame, independent of EV and hand storage."""
    if inputs.value("hero.to_act") is not True or inputs.value("table_id") is None:
        return (), ()
    pot, collected = inputs.value("pot.total"), inputs.value("pot.collected")
    stack = inputs.value(f"seat.{hero}.stack")
    if any(type(value) is not int or value < 0 for value in (pot, collected, stack)):
        return (), ()
    wagers = {}
    for seat in range(1, 10):
        key = f"seat.{seat}.bet"
        value = inputs.value(key)
        occupied = observation.fields.get(f"seat.{seat}.occupied")
        if (value is None and seat != hero and inputs.fields[key].status == "unknown"
                and occupied and occupied.value is False and occupied.confidence >= CONFIDENCE):
            continue
        if type(value) is not int or value < 0:
            return (), ()
        wagers[seat] = value
    if collected+sum(wagers.values()) != pot:
        return (), ()
    outstanding = max(wagers.values())-wagers[hero]
    cost = min(stack, outstanding)
    # With a short all-in, the entire displayed pot is not a valid denominator.
    threshold = Fraction(cost, pot+cost) if cost > 0 and cost == outstanding else None
    fields = ("pot.total", "pot.collected", "hero.to_act", f"seat.{hero}.stack",
              *(f"seat.{seat}.bet" for seat in wagers))
    return (("call_cost", cost), ("source", "reconciled_wagers"),
            ("displayed_pot", pot), ("gross_equity_if_full_pot_eligible", threshold)), tuple(
        key for key in fields if inputs.fields[key].status == "provisional")


def assess_frame(observation, state, scenario, *, source_hash, index, received_ns, now_ns, inputs, priors=None):
    if now_ns >= received_ns+FRESH_NS or state.evidence != observation.frame_id:
        return Review("expired_or_stale_frame")
    if observation.status != "ok":
        return Review(observation.status)
    if scenario is not None:
        if scenario["source_sha256"] != source_hash or scenario["frame"] != index:
            return Review("scenario_not_bound_to_current_frame")
        if inputs.value("table_id") is not None and inputs.value("table_id") != scenario["table"]:
            return Review("wrong_table", conflicts=("table_id",))
    required = list(REQUIRED)
    if scenario:
        prefix, _, _ = decision_prefix(scenario)
        folded = {item.seat for item in prefix if item.kind == "fold"}
        required.extend(f"seat.{seat}.bet" for seat in scenario["stacks"])
        if inputs.value("table_id") != "SYNTHETIC":
            required.extend(f"seat.{seat}.stack" for seat in scenario["stacks"] if int(seat) not in folded)
        required.extend(key for key in scenario.get("squid_context", ()) if key in inputs.fields)
    missing = tuple(key for key in required if inputs.fields[key].status == "unknown")
    conflicts = tuple(key for key in required if inputs.fields[key].status == "conflict")
    if missing or conflicts:
        issues = missing + conflicts
        reason = "amount_unconfirmed" if missing and all(key.endswith(".bet") for key in issues) else "field_unconfirmed"
        if any(key.endswith(".bet") for key in missing):
            missing += ("call_cost",)
        return Review(reason + " " + ", ".join(f"{key} ({inputs.fields[key].raw.reason})" for key in issues),
                      missing=missing, conflicts=conflicts)
    if state.status not in {"ok", "amount_unconfirmed", "key_field_unconfirmed", "table_unconfirmed"}:
        return Review(state.status)
    if inputs.value("hero.to_act") is not True:
        item = inputs.fields["hero.to_act"]
        return Review("hero_turn_unconfirmed", missing=("hero.to_act",) if item.status == "unknown" else (),
                      conflicts=("hero.to_act",) if item.status == "conflict" else ())
    if state.table_id is not None and state.table_id != inputs.value("table_id"):
        return Review("table_state_conflict", conflicts=("table_id",))
    if state.valid_until_ns is not None and state.valid_until_ns <= observation.capture_ns:
        return Review("expired_or_stale_frame")
    if scenario is None:
        return Review("no_bound_hand_ledger", missing=("offline_scenario",))
    board_keys = tuple(f"board.{i}" for i in range(1, 6))
    hero_keys = ("hero.1", "hero.2")
    board_slots = tuple(inputs.value(key) for key in board_keys)
    board = tuple(card for card in board_slots if isinstance(card, str))
    hero = tuple(inputs.value(key) for key in hero_keys)
    if (len(board) not in STREETS or board_slots != board+(False,)*(5-len(board))
            or any(not isinstance(card, str) for card in hero)
            or len(set(board+hero)) != len(board)+2):
        return Review("board_or_hole_cards_conflict", conflicts=board_keys+hero_keys)
    conflicts = (*(() if tuple(scenario["board"]) == board else board_keys),
                 *(() if set(scenario["hero_cards"]) == set(hero) else hero_keys),
                 *(() if scenario["dealer"] == inputs.value("dealer") else ("dealer",)))
    if conflicts:
        return Review("hand_context_mismatch", conflicts=conflicts)
    current = replace(state, visible_cards=board, hero_cards=hero, street=STREETS[len(board)],
                      table_id=inputs.value("table_id"), pot=inputs.value("pot.total"), dealer=inputs.value("dealer"))
    if type(current.pot) is not int or current.pot < 0:
        return Review("invalid_pot", conflicts=("pot.total",))
    return analyze(scenario, current, inputs, priors)
