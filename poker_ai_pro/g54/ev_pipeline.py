"""Validate an externally reviewed conditional tree and reuse the settlement core."""
from dataclasses import asdict, replace
from fractions import Fraction
from time import perf_counter_ns, thread_time_ns
from types import SimpleNamespace

from .poker_math.cards import validate_cards
from .poker_math.ledger import Action, build_ledger
from .poker_math.settlement import EXTRA_KINDS, ExtraAccount, ScenarioRules, settle
from .poker_math.value import Branch, incremental_ev
from .poker_math.squid_round import RULE_ID, SEATS, SquidRound
from .river_analysis import joint_deals, payoff_kernel, study
from .rules import RAKE_BASELINE
from ..seat_rules import rotate_after
from .poker_math.squid_round import observed_round
from .strategy.sqlite_lookup import digest, encode


class EVIncomplete(ValueError):
    """An action, probability or terminal posting lacks sufficient evidence."""


def _evidence(record):
    token = record.get("source_sha256")
    return (record.get("review_status") == "VERIFIED" and isinstance(record.get("source"),str)
            and bool(record["source"].strip()) and isinstance(token,str) and len(token) == 64
            and all(ch in "0123456789abcdef" for ch in token))


def _probability(pair):
    if (type(pair) is not list or len(pair)!=2 or any(type(v) is not int for v in pair)
            or not 0 < pair[0] <= pair[1]):
        raise EVIncomplete("Invalid positive rational conditional probability")
    return Fraction(*pair)


def _ratio(value):
    return [value.numerator,value.denominator]


def _squid_round(bound, strategy, policy, profile):
    variant = profile.get("squid_rules")
    if variant == "NONE":
        if policy.get("external_accounts") != "VERIFIED_NOT_APPLICABLE":
            raise EVIncomplete("Unknown external accounts for ordinary chip EV")
        return None
    squid = policy.get("squid")
    owners = bound.state.squid_owners
    if (variant != RULE_ID or strategy.get("squid_rules") != RULE_ID
            or policy.get("external_accounts") != "AUDITED_SQUID_ONLY"
            or not isinstance(squid, dict) or not _evidence(squid)
            or squid.get("award_policy_reviewed") is not True
            or squid.get("round_id") != bound.provenance.get("squid_round_id")
            or not isinstance(squid.get("round_id"),str) or not squid["round_id"].strip()
            or set(dict(bound.snapshot.starting_stacks)) != SEATS
            or not isinstance(owners,tuple) or len(owners)!=9
            or any(value not in ("present","absent") for value in owners)):
        raise EVIncomplete("Missing exact squid strategy, reviewed award policy, or bound nine-seat round")
    blinds=bound.provenance.get("blinds")
    if not isinstance(blinds,(list,tuple)) or len(blinds)!=2 or blinds[1]!=bound.ledger.big_blind:
        raise EVIncomplete("Verified blinds do not match the ledger")
    current = observed_round(owners, bound.state.squid_remaining,
                             dict(bound.snapshot.starting_stacks), blinds[1])
    if current is None or sorted(current.holders)!=squid.get("holders"):
        raise EVIncomplete("Current squid ownership conflicts with the continuation model")
    unit = squid.get("amount_unit")
    if unit == "TABLE_CHIPS":
        ratio = squid.get("chips_per_settlement_unit")
        if (not isinstance(ratio,list) or len(ratio)!=2
                or any(type(x) is not int or x<=0 for x in ratio)):
            raise EVIncomplete("Missing reviewed conversion from squid units to table chips")
        conversion = Fraction(*ratio)
    elif unit == "SQUID_SETTLEMENT_UNITS":
        conversion = None
    else:
        raise EVIncomplete("Squid payment unit is unknown")
    return current, conversion


def _squid_from_pots(round_state, payload, pots):
    """Settlement orders the main pot first. Side pots never award a squid."""
    if not pots or not pots[0].winners or len(set(pots[0].winners))!=len(pots[0].winners):
        raise EVIncomplete("Missing confirmed main pot winner")
    return _squid_branch(round_state, payload, set(pots[0].winners))


def _squid_branch(round_state, payload, winners, *, board=(), holes=None):
    if not isinstance(payload,dict):
        raise EVIncomplete("Missing reviewed squid branch")
    if not winners:
        raise EVIncomplete("Missing eligible hand winner")
    try:
        expected = round_state.award_for_pot(set(winners))
    except ValueError as exc:
        raise EVIncomplete(str(exc)) from exc
    award=payload.get("award_seat",expected)
    if (award is not None and type(award) is not int) or award!=expected:
        raise EVIncomplete("Squid award disagrees with the resolved pot outcome")
    after = round_state.after_hand(award)
    weights = payload.get("payer_probabilities")
    if weights is not None:
        if not isinstance(weights,dict) or any(str(seat) not in tuple(map(str,SEATS)) for seat in weights):
            raise EVIncomplete("Invalid squid payer seat keys")
        parsed = {}
        for seat,pair in weights.items():
            if not isinstance(pair,list) or len(pair)!=2 or type(pair[0]) is not int:
                raise EVIncomplete("Invalid squid payer rational")
            parsed[int(seat)] = (Fraction(0) if pair[0]==0 and type(pair[1]) is int and pair[1]>0
                                 else _probability(pair))
        weights = parsed
    transfers = after.expected_transfers(weights)
    return {"holders_after_hand":sorted(after.holders),"closed":after.complete,
            "big_blind":after.big_blind,"payment_per_winner":after.payment_per_winner,
            "transfer_ev_by_seat":{seat:_ratio(value) for seat,value in transfers.items()}}


def _river_study(ranges, board, policy, ev, check, hero):
    classifications=policy.get("river_bluff_classes")
    if not isinstance(classifications,dict) or not classifications:
        raise EVIncomplete("River sensitivity needs reviewed physical bluff/value classes")
    rows={seat:[(tuple(sorted(combo.cards)),combo.weight,"FIXED") for combo in combos]
          for seat,combos in ranges.items()}
    subjects=[]
    for key,record in classifications.items():
        seat=int(key)
        if str(seat)!=key or seat==hero or seat not in rows or not isinstance(record,dict) or not _evidence(record):
            raise EVIncomplete("Invalid river bluff class identifier or source")
        bluffs=[tuple(sorted(cards)) for cards in record["bluff"]]
        values=[tuple(sorted(cards)) for cards in record["value"]]
        if (set(bluffs)&set(values) or len(set(bluffs))!=len(bluffs) or len(set(values))!=len(values)
                or set(bluffs)|set(values)!={cards for cards,_,_ in rows[seat]} or not bluffs or not values):
            raise EVIncomplete("River class partition does not match the exact reviewed range")
        rows[seat]=[(cards,weight,"BLUFF" if cards in bluffs else "VALUE")
                    for cards,weight,_ in rows[seat]]
        subjects.append(seat)
    try:
        probabilities,_=joint_deals({seat:{cards:Fraction(weight) for cards,weight,_ in row}
                                      for seat,row in rows.items()},board,check=check)
        kernel=payoff_kernel(ev,probabilities)
        tests=[study(rows,board,seat,kernel,check=check) for seat in subjects]
    except (ValueError,KeyError) as exc:
        raise EVIncomplete(str(exc)) from exc

    def serial(item):
        if isinstance(item,Fraction):
            return _ratio(item)
        if isinstance(item,dict):
            return {key:serial(value) for key,value in item.items()}
        if isinstance(item,(tuple,list)):
            return [serial(value) for value in item]
        return item
    return {"status":"DECISION_SENSITIVE" if any(t["status"]=="DECISION_SENSITIVE" for t in tests)
            else "STABLE_IN_GRID","subjects":serial(tests),
            "scope":"ONE_SEAT_AT_A_TIME_DIAGNOSTIC_NOT_A_REAL_PRIOR"}


def candidates(legal, strategy, size_record):
    from .p1_engine import LegalActionEngine
    if not _evidence(size_record) or not isinstance(size_record.get("sizes"),dict):
        raise EVIncomplete("Missing reviewed legal size manifest")
    declared=size_record["sizes"]
    if not set(declared) <= {"BET","RAISE"}:
        raise EVIncomplete("Unknown discretionary sizing type")
    by_kind={d["action_type"]:d for d in legal}
    by_solver={}
    for action in strategy["action_order"]:
        kind=action["kind"].upper().replace("-","_")
        if kind in ("BET","RAISE"):
            by_solver.setdefault(kind,set()).add(action["street_total_chips"])
    rows={}
    for kind,domain in by_kind.items():
        if kind not in ("BET","RAISE"):
            amounts={domain["target_amount"]}
        else:
            supplied=declared.get(kind,[])
            if not isinstance(supplied,list) or any(type(t) is not int for t in supplied):
                raise EVIncomplete("Reviewed discrete sizing must be integer chips")
            amounts=set(supplied)|by_solver.get(kind,set())
            if not amounts or (domain["max_amount"]>domain["min_amount"] and len(amounts)<2):
                raise EVIncomplete("A variable legal domain requires multiple reviewed sizes")
        committed=domain["min_amount"]-domain["increment_range"][0]
        for amount in sorted(amounts):
            LegalActionEngine().validate(domain,amount)
            cid=f"{kind}:{amount}"
            rows[cid]=dict(action_id=cid,action_type=kind,target_amount=amount,
                additional_cost=amount-committed,legality_status="VERIFIED",
                action_source="SOLVER_AND_LEGAL_DOMAIN" if amount in by_solver.get(kind,set())
                else ("REVIEWED_SIZE_AND_LEGAL_DOMAIN" if kind in ("BET","RAISE") else "LEGAL_DOMAIN"))
    if set(declared)-by_kind.keys():
        raise EVIncomplete("Sizing manifest contains an unavailable action type")
    return rows


def evaluate_ev(bound, legal, strategy, ranges, audit, context, *, check, metrics):
    from .p1_engine import LegalActionEngine, Rejected, terminal_balances
    from .p1_rules import derive_limits
    start,cpu=perf_counter_ns(),thread_time_ns()
    metrics.update(ev_candidates_ms=0.0,ev_branch_replay_ms=0.0,ev_probability_ms=0.0,
                   ev_settlement_ms=0.0,ev_aggregation_ms=0.0,ev_settlement_calls=0,
                   ev_prefix_cache_hits=0,ev_prefix_builds=0,ev_extra_equity_calls=0,ev_terminal_branches=0)
    try:
        return _evaluate(bound,legal,strategy,ranges,audit,context,check,metrics,
                         LegalActionEngine,Rejected,terminal_balances,derive_limits)
    finally:
        metrics.update(ev_ms=(perf_counter_ns()-start)/1e6,
                       ev_cpu_ms=(thread_time_ns()-cpu)/1e6)


def _evaluate(bound, legal, strategy, ranges, audit, context, check, metrics,
              engine, rejected, terminal_balances, derive_limits):
    scope=context.get("model",{})
    model_hash=digest(encode({k:context.get(k) for k in ("sizes","settlement","trees")}))
    expected_ranges={seat:row["normalized_support_sha256"] for seat,row in audit.items()}
    baseline_ranges = {seat:row.get("conditioning", {}).get("baseline_sha256", expected_ranges[seat])
                       for seat,row in audit.items()}
    dynamic = expected_ranges != baseline_ranges
    if (not _evidence(scope) or scope.get("data_class")!=strategy["source_type"]
            or scope.get("package_hash")!=strategy["package_hash"]
            or scope.get("prefix_sha256")!=digest(encode(asdict(bound.ledger)))
            or scope.get("range_support")!=baseline_ranges or scope.get("tree_sha256")!=model_hash
            or scope.get("coverage")!="AUDITED_CONDITIONAL_SUPPORT"
            or scope.get("payoff_unit")!="TABLE_CHIPS"):
        raise EVIncomplete("No reviewed joint conditional model bound to this node, ledger and ranges")
    if dynamic and (bound.state.street != "river"
                    or scope.get("river_joint_support") != "REVIEWED_EXPLICIT_DEALS"
                    or scope.get("range_reweighting") != "REVIEWED_RIVER_JOINT"):
        raise EVIncomplete("Adjusted ranges require a reviewed EV model that authorizes joint-root reweighting")
    policy=context.get("settlement",{})
    profile=bound.provenance.get("legal_rule_profile",{})
    if (not _evidence(policy) or profile.get("settlement_sha256")!=digest(encode(policy))
            or profile.get("rake_percent")!=RAKE_BASELINE["rate_bps"]/100
            or profile.get("rake_cap")!=RAKE_BASELINE["hand_cap"]):
        raise EVIncomplete("Missing bound settlement and external-flow rules supported by the existing core")
    squid_context=_squid_round(bound,strategy,policy,profile)
    rules=ScenarioRules(**policy["rules"])
    if any(getattr(rules,k)=="unknown" for k in ("basis","eligibility","rounding","allocation","odd_chips")):
        raise EVIncomplete("Unknown settlement policy")
    extras=tuple(ExtraAccount(k,"not_applicable",policy["source"]) for k in EXTRA_KINDS)
    t=perf_counter_ns()
    try:
        wanted=candidates(legal,strategy,context.get("sizes",{}))
    except rejected as exc:
        raise EVIncomplete(str(exc)) from exc
    trees=context.get("trees")
    if not isinstance(trees,dict) or set(trees)!=set(wanted):
        raise EVIncomplete("Missing or extra action/size tree")
    metrics["ev_candidates_ms"]=(perf_counter_ns()-t)/1e6
    hero=bound.hero_seat
    dealt=dict(bound.snapshot.starting_stacks)
    action_prefix=tuple(Action(**a) for a in bound.provenance["actions"])
    original_board=tuple(bound.state.visible_cards)
    origin=len(bound.ledger.entries)
    sb,bb=bound.provenance["small_blind"],bound.provenance["big_blind"]
    support={seat:{tuple(sorted(combo.cards)) for combo in combos} for seat,combos in ranges.items()}
    current_deals = baseline_deals = None
    if dynamic:
        current = {seat:{tuple(sorted(c.cards)): Fraction(c.weight) for c in combos}
                   for seat, combos in ranges.items()}
        baseline = {seat:dict(weights) for seat, weights in current.items()}
        for seat, row in audit.items():
            tuning = row.get("conditioning")
            if tuning:
                baseline[int(seat)] = {tuple(w["cards"]): Fraction(w["baseline_mass"]) for w in tuning["weights"]}
        current_deals, _ = joint_deals(current, original_board, check=check)
        baseline_deals, _ = joint_deals(baseline, original_board, check=check)
    cache={(action_prefix,False):bound.ledger}
    visits=0

    def work(actions, closed=False):
        t=perf_counter_ns()
        key=(actions,closed)
        if key in cache:
            metrics["ev_prefix_cache_hits"]+=1
        else:
            cache[key]=build_ledger(dealt,sb,bb,actions,closed=closed)
            metrics["ev_prefix_builds"]+=1
        metrics["ev_branch_replay_ms"]+=(perf_counter_ns()-t)/1e6
        return cache[key]

    def state_at(actions,street,actor,board):
        ledger=work(actions)
        if ledger.unresolved!=("action_not_closed",):
            raise EVIncomplete("Continuation ledger rejected a prior action")
        paid=ledger.balances("ante","blind","wager")
        refunds=ledger.balances("refund")
        remaining={seat:dealt[seat]-paid[seat]+refunds[seat] for seat in dealt}
        committed=[0]*9
        for entry in ledger.entries:
            if entry.street==street and entry.kind in ("blind","wager","refund"):
                committed[entry.seat-1]+=entry.amount if entry.kind!="refund" else -entry.amount
        snapshot=SimpleNamespace(starting_stacks=tuple(dealt.items()),remaining=remaining,
                                 street_contributions=tuple(committed),active=ledger.active)
        return replace(bound,hero_seat=actor,ledger=ledger,snapshot=snapshot,
                       state=replace(bound.state,street=street,visible_cards=board,actor=actor))

    def action_for(actions, street, board, spec):
        seat,kind,target=spec["seat"],spec["action_type"],spec["target_amount"]
        local=state_at(actions,street,seat,board)
        legal_by_type={r["action_type"]:r for r in engine().generate(local,derive_limits(local))}
        if kind not in legal_by_type:
            raise EVIncomplete("Continuation uses an illegal action")
        engine().validate(legal_by_type[kind],target)
        committed=local.snapshot.street_contributions[seat-1]
        if kind in ("FOLD","CHECK"):
            return Action(street,seat,kind.lower())
        return Action(street,seat,"wager",target-committed,"incremental")

    def traverse(node, actions, board, probability, path, branches, facts, river_deal=None):
        nonlocal visits
        check()
        visits+=1
        if visits>10000 or len(path)>80:
            raise EVIncomplete("Conditional tree exceeds the supported node or depth bound")
        street={0:"preflop",3:"flop",4:"turn",5:"river"}[len(board)]
        if "terminal" in node:
            payload=node["terminal"]
            if set(node)!={"terminal"} or not isinstance(payload,dict):
                raise EVIncomplete("Terminal cannot also contain successors")
            local=state_at(actions,street,hero,board)
            derive_limits(local,closed_street=True)
            if (len(local.ledger.active)>1 and
                    (len(board)!=5 or (payload.get("type")!="SHOWDOWN"))):
                raise EVIncomplete("A contest needs a complete showdown, including the runout")
            if len(local.ledger.active)==1 and payload.get("type")!="FOLD_WIN":
                raise EVIncomplete("Single-survivor terminal must identify a fold win")
            hole_payload=payload.get("holes")
            if not isinstance(hole_payload,dict):
                raise EVIncomplete("Missing terminal physical cards map")
            holes={int(k):tuple(v) for k,v in hole_payload.items()}
            if any(seat not in support or tuple(sorted(hand)) not in support[seat]
                   for seat,hand in holes.items()):
                raise EVIncomplete("Physical hand is outside seat range support")
            if {int(k) for k in hole_payload}!=set(holes) or len(holes)!=len(hole_payload):
                raise EVIncomplete("Duplicate or invalid terminal seat key")
            if len(local.ledger.active)>1 and set(holes)!=set(ranges):
                raise EVIncomplete("Showdown must bind all decision-active physical holdings")
            if river_deal is not None and {seat:tuple(sorted(cards)) for seat,cards in holes.items()} != dict(river_deal):
                raise EVIncomplete("Terminal holdings differ from the conditioned river deal")
            holes.setdefault(hero,tuple(bound.state.hero_cards))
            validate_cards(board+tuple(c for cards in holes.values() for c in cards))
            if len(local.ledger.active)>1 and street!="river":
                raise EVIncomplete("Future streets missing")
            ledger=work(actions,True)
            if ledger.entries[:origin]!=bound.ledger.entries:
                raise EVIncomplete("Terminal ledger changed sunk decision history")
            t=perf_counter_ns()
            settled=settle(ledger,board=board,holes=holes,rules=rules,button=bound.state.dealer,extras=extras,
                           clockwise_order=rotate_after(profile["clockwise_dealt_seats"],bound.state.dealer))
            terminal=terminal_balances(ledger,settled,dealt)
            metrics["ev_settlement_calls"]+=1
            metrics["ev_settlement_ms"]+=(perf_counter_ns()-t)/1e6
            path_id="/".join(path)
            branches.append(Branch(path_id,probability,ledger,settled,origin))
            paid=sum(e.amount for e in ledger.entries[origin:] if e.seat==hero and e.kind=="wager")
            payoff=terminal[hero]-dict(bound.snapshot.remaining)[hero]
            facts.append(dict(branch_id=path_id,branch_probability=_ratio(probability),
                         terminal_stack=terminal,pot_distribution=[asdict(p) for p in settled.pots],
                         rake=settled.rake_total,refund=settled.refunds,additional_investment=paid,
                         net_payoff=payoff,settlement_source=policy["source"],
                         settlement_source_sha256=policy["source_sha256"],board=board,
                         continuation_actions=[asdict(a) for a in actions[len(action_prefix):]]))
            if river_deal is not None:
                facts[-1]["river_deal"]=river_deal
            if squid_context is not None:
                try:
                    facts[-1]["squid"]=_squid_from_pots(
                        squid_context[0],payload.get("squid"),settled.pots)
                except ValueError as exc:
                    raise EVIncomplete(str(exc)) from exc
            metrics["ev_terminal_branches"]+=1
            return
        t=perf_counter_ns()
        children=node.get("edges")
        support_ids=node.get("support")
        if not isinstance(children,list) or not children or not isinstance(support_ids,list):
            raise EVIncomplete("Conditional branch is missing reviewed support or outcomes")
        ids=[edge["id"] for edge in children]
        if (any(not isinstance(i,str) or not i or "/" in i for i in ids)
                or len(set(ids))!=len(ids) or ids!=support_ids):
            raise EVIncomplete("Conditional transition coverage mismatch")
        weights=[_probability(e["p"]) for e in children]
        if sum(weights)!=1:
            raise EVIncomplete("Conditional weights must sum to one before aggregation")
        kinds={edge["step"].get("type") for edge in children}
        if len(kinds)!=1:
            raise EVIncomplete("A conditional node must use one outcome type")
        def physical_key(step):
            if step.get("type")=="reveal":
                return encode(sorted(step["cards"]))
            if step["type"] in ("deal_condition","river_deal"):
                return encode({k:sorted(v) for k,v in step["holes"].items()})
            return encode(step)
        if len({physical_key(edge["step"]) for edge in children})!=len(children):
            raise EVIncomplete("Duplicated conditional transition")
        if dynamic and len(path) == 1:
            if kinds != {"river_deal"}:
                raise EVIncomplete("Adjusted ranges require complete reviewed river deals at each candidate root")
            deals = [tuple(sorted((int(seat), tuple(sorted(cards))) for seat, cards in edge["step"]["holes"].items()))
                     for edge in children]
            if set(deals) != set(baseline_deals) or any(
                    baseline_deals[deal] != weight for deal, weight in zip(deals, weights, strict=True)):
                raise EVIncomplete("Reviewed river root does not equal the full baseline joint distribution")
            weights = [current_deals[deal] for deal in deals]
        if kinds=={"action"} and len({e["step"]["seat"] for e in children})!=1:
            raise EVIncomplete("Action probabilities must refer to one next actor")
        metrics["ev_probability_ms"]+=(perf_counter_ns()-t)/1e6
        for edge,weight in zip(children,weights,strict=True):
            check()
            step=edge["step"]
            next_actions,next_board,next_deal=actions,board,river_deal
            if step["type"]=="action":
                next_actions=actions+(action_for(actions,street,board,step),)
            elif step["type"]=="reveal":
                local=state_at(actions,street,hero,board)
                derive_limits(local,closed_street=True)
                new=tuple(step["cards"])
                if len(local.ledger.active)<2 or len(new)!=(3 if not board else 1) or len(board)>=5:
                    raise EVIncomplete("Invalid future street transition")
                validate_cards(board+new+tuple(bound.state.hero_cards))
                next_board=board+new
            elif step["type"]=="river_deal":
                if (bound.state.street!="river" or len(path)!=1 or river_deal is not None
                        or scope.get("river_joint_support")!="REVIEWED_EXPLICIT_DEALS"):
                    raise EVIncomplete("River physical deals require an audited root distribution")
                recorded=step.get("holes")
                if not isinstance(recorded,dict) or set(recorded)!={str(seat) for seat in support}:
                    raise EVIncomplete("River deal must bind every decision-active seat")
                next_deal=tuple(sorted((int(seat),tuple(sorted(cards))) for seat,cards in recorded.items()))
                if any(cards not in support[seat] for seat,cards in next_deal):
                    raise EVIncomplete("Novel physical holding in conditional river deal")
                if dict(next_deal).get(hero)!=tuple(sorted(bound.state.hero_cards)):
                    raise EVIncomplete("Conditional river deal changes hero cards")
                validate_cards(board+tuple(card for _,cards in next_deal for card in cards))
            elif step["type"]=="deal_condition":
                # A reviewed joint physical-deal leaf; independent seat marginals are not used.
                if "terminal" not in edge["next"] or step.get("holes")!=edge["next"]["terminal"].get("holes"):
                    raise EVIncomplete("Physical deal condition is not bound to terminal holdings")
            else:
                raise EVIncomplete("Unsupported conditional transition type")
            traverse(edge["next"],next_actions,next_board,probability*weight,
                     path+[edge["id"]],branches,facts,next_deal)

    output={}
    try:
        for cid,candidate in wanted.items():
            check()
            row_timer=perf_counter_ns()
            chosen=action_for(action_prefix,bound.state.street,original_board,dict(candidate,seat=hero))
            branches,facts=[],[]
            traverse(trees[cid],action_prefix+(chosen,),original_board,Fraction(1),[cid],branches,facts)
            if not branches or sum(b.weight for b in branches)!=1:
                raise EVIncomplete("Incomplete terminal probability coverage")
            t=perf_counter_ns()
            value=incremental_ev(cid,hero,branches)
            if (value.unresolved or value.net_ev is None
                    or value.net_ev!=sum(b.weight*f["net_payoff"] for b,f in zip(branches,facts,strict=True))):
                raise EVIncomplete("Terminal stacks disagree with incremental net EV")
            metrics["ev_aggregation_ms"]+=(perf_counter_ns()-t)/1e6
            output[cid]=dict(candidate,ev=float(value.net_ev),ev_fraction=_ratio(value.net_ev),
                branch_count=len(branches),probability_coverage=1,uncertainty="CONDITIONAL_ON_REVIEWED_MODEL",
                computation_time_ms=(perf_counter_ns()-row_timer)/1e6,strategy_source=strategy["solver_source"],
                calculation_status="COMPLETE",branches=facts)
            if squid_context is not None:
                row=output[cid]
                squid_ev=sum(branch.weight*Fraction(*fact["squid"]["transfer_ev_by_seat"][hero])
                             for branch,fact in zip(branches,facts,strict=True))
                conversion=squid_context[1]
                row.update(chip_ev_fraction=_ratio(value.net_ev),
                           squid_ev_fraction=_ratio(squid_ev),squid_ev_unit="SQUID_SETTLEMENT_UNITS")
                if conversion is not None:
                    combined=value.net_ev+squid_ev*conversion
                    row.update(ev=float(combined),ev_fraction=_ratio(combined),
                               squid_ev_in_table_chips_fraction=_ratio(squid_ev*conversion))
    except rejected as exc:
        if str(exc.status) in ("STALE_RESULT","CALCULATION_TIMEOUT","CALCULATION_CANCELLED"):
            raise
        raise EVIncomplete(str(exc)) from exc
    best=max(Fraction(*row["ev_fraction"]) for row in output.values())
    check()
    result=dict(status="COMPLETE",data_class=strategy["source_type"],unit="TABLE_CHIPS",
                scope="ALL_LEGAL_ACTION_TYPES_AND_REVIEWED_DISCRETE_SIZES",
                model_source=scope["source"],model_sha256=model_hash,actions=output,
                range_probability_basis="CONDITIONED_RIVER_JOINT" if dynamic else "REVIEWED_BASELINE",
                ev_best_candidates=[cid for cid,row in output.items() if Fraction(*row["ev_fraction"])==best],
                strategy_mixed_frequencies=strategy["action_frequencies"],
                gto_mixed_frequencies=(strategy["action_frequencies"] if strategy["source_type"]=="VERIFIED"
                                       and strategy["strategy_quality"]=="EXACT_SOLVER" else None),
                selection_eligible=squid_context is None or squid_context[1] is not None,
                actual_recommendation=None,
                exploit_recommendation=None, cash_ev="NOT_EXECUTED", squid_survival_value=(
                    "NOT_EXECUTED" if squid_context is None else
                    "SEPARATE_UNITS" if squid_context[1] is None else "INCLUDED_IN_EV")) | (
                    {"selection_eligible":squid_context[1] is not None} if squid_context is not None else {}) | (
                    {"squid_hero_seat":hero,"squid_conversion":_ratio(squid_context[1])}
                    if squid_context is not None and squid_context[1] is not None
                    and scope.get("river_joint_support")=="REVIEWED_EXPLICIT_DEALS" else {})
    if scope.get("river_joint_support")=="REVIEWED_EXPLICIT_DEALS":
        start=perf_counter_ns()
        result["river_sensitivity"]=_river_study(ranges,original_board,policy,result,check,hero)
        metrics["river_sensitivity_ms"]=(perf_counter_ns()-start)/1e6
    check()
    return result
