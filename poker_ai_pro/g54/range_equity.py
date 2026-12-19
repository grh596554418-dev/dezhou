"""Decision-bound physical ranges and the existing Equity core."""
from functools import reduce
from math import gcd
import re
from time import monotonic, perf_counter_ns, thread_time_ns

from .poker_math.cards import validate_cards
from .poker_math.equity import Combo, EquityProfile, equity
from .strategy.sqlite_lookup import digest, encode
from ..g54_conditioning import adjusted_weights, as_route


class RangeUnavailable(ValueError):
    """An exact, reviewed baseline or usable physical support is absent."""


def _hex(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def _matches(record, kind, condition, namespace):
    return (isinstance(record, dict) and record.get("kind") == kind
            and record.get("condition") == condition and record.get("source_type") == namespace
            and record.get("review_status") == "VERIFIED" and _hex(record.get("source_sha256"))
            and isinstance(record.get("source"), str) and bool(record["source"].strip())
            and isinstance(record.get("version"), str) and bool(record["version"].strip()))


def _choose(record, condition, namespace, player):
    default = record.get("baseline")
    kind = {"DEMO":"DEMO_BASELINE_RANGE","RESEARCH":"RESEARCH_BASELINE_RANGE",
            "VERIFIED":"GTO_BASELINE_RANGE"}[namespace]
    if not _matches(default, kind, condition, namespace):
        raise RangeUnavailable("Missing reviewed baseline range for seat "+str(condition["seat"]))
    adjustment = record.get("adjustment")
    if not isinstance(adjustment, dict):
        return default, "NO_AUDITED_ADJUSTMENT", None
    if (player is None or adjustment.get("player_id") != player
            or adjustment.get("baseline_sha256") != digest(encode(default))
            or not _matches(adjustment, "OPPONENT_EXPLOIT_RANGE", condition, namespace)
            or not _hex(adjustment.get("conditional_evidence_sha256"))):
        return default, "UNVERIFIED_PLAYER_OR_CONDITION", None
    n = adjustment.get("sample_count")
    if type(n) is not int or n < 5:
        return default, "INSUFFICIENT_SAMPLES", n if type(n) is int and n >= 0 else None
    return adjustment, "AUDITED_ADJUSTMENT", n


def _physical_rows(record, blocked, check, metrics, condition_weights=None):
    source = record.get("combos")
    if not isinstance(source, list) or not 1 <= len(source) <= 1326:
        raise RangeUnavailable("Expected reviewed positive-weight physical card combinations")
    started = perf_counter_ns()
    allowed = {}
    seen = set()
    for i, entry in enumerate(source):
        if i % 64 == 0:
            check()
        try:
            cards = tuple(sorted(validate_cards(entry["cards"])))
            weight = entry["weight"]
        except (KeyError, TypeError, ValueError) as exc:
            raise RangeUnavailable("Invalid physical combination") from exc
        if len(cards) != 2 or cards in seen or type(weight) is not int or not 1 <= weight <= 2**32:
            raise RangeUnavailable("Duplicate cards or invalid integer range weights")
        seen.add(cards)
        if not blocked.intersection(cards):
            allowed[cards] = weight
    metrics["blocker_ms"] += (perf_counter_ns()-started)/1e6
    if not allowed:
        raise RangeUnavailable("Known cards block an entire opponent range")
    tuning = None
    if condition_weights is not None:
        original = dict(allowed)
        allowed, tuning = condition_weights(allowed)
        original_total, adjusted_total = sum(original.values()), sum(allowed.values())
        divisor = reduce(gcd, original.values())
        tuning["baseline_sha256"] = digest(encode([[cards, weight//divisor] for cards, weight in sorted(original.items())]))
        tuning["weights"] = [{"cards": cards, "baseline_mass": weight, "baseline": weight/original_total,
                              "conditioned": allowed[cards]/adjusted_total} for cards, weight in sorted(original.items())]
    started = perf_counter_ns()
    factor = reduce(gcd, allowed.values())
    combos = tuple(Combo(cards, weight//factor) for cards,weight in sorted(allowed.items()))
    denominator = sum(x.weight for x in combos)
    fingerprints = [[x.cards,x.weight] for x in combos]
    audit = dict(input_combos=len(source), blocked_combos=len(source)-len(combos),
                 available_combos=len(combos), denominator=denominator,
                 normalization="exact mass: each integer numerator divided by common denominator",
                 normalized_mass=1, normalized_support_sha256=digest(encode(fingerprints)))
    metrics["range_normalization_ms"] += (perf_counter_ns()-started)/1e6
    if tuning is not None:
        audit["conditioning"] = tuning
    return combos, audit


def build_ranges(bound, strategy, *, check, metrics):
    """Read independently reviewed ranges bound to this strategy node and each seat."""
    start = perf_counter_ns()
    metrics.update(blocker_ms=0.0,range_normalization_ms=0.0)
    context = bound.provenance.get("equity_context")
    if (not isinstance(context, dict) or context.get("strategy_package_hash") != strategy["package_hash"]
            or not isinstance(context.get("ranges"), dict)):
        raise RangeUnavailable("No reviewed opponent ranges bound to this exact strategy package")
    seats = bound.provenance["strategy_context"]["seats"]
    positions = dict(zip(seats,bound.provenance["strategy_context"]["positions"],strict=True))
    hero = bound.hero_seat
    remaining = dict(bound.snapshot.remaining)
    opponents = set(bound.snapshot.active)-{hero}
    roster = bound.provenance.get("reviewed_player_ids", {})
    if not isinstance(roster, dict):
        raise RangeUnavailable("Invalid reviewed player roster")
    players = [roster.get(str(i)) for i in {hero}|opponents]
    known_players = [v for v in players if v is not None]
    if (any(type(v) not in (str,int) or not str(v).strip() for v in known_players)
            or len({str(v) for v in known_players}) != len(known_players)):
        raise RangeUnavailable("Reviewed identities must belong to independent seats")
    if not opponents or set(context["ranges"]) != {str(i) for i in opponents}:
        raise RangeUnavailable("Provide a separate reviewed range for each active opponent")
    board = tuple(bound.state.visible_cards)
    hero_cards = tuple(bound.state.hero_cards)
    blocked = set(validate_cards(board+hero_cards))
    namespace = bound.provenance["data_class"]
    if namespace != strategy["source_type"]:
        raise RangeUnavailable("Strategy and opponent range namespaces differ")
    ranges = {hero:(Combo(hero_cards),)}
    audit = {}
    setup = bound.provenance.get("range_conditioning")
    prefix = (as_route(bound.provenance.get("panel_route", ()), bound.state.street, bound.provenance["frame"])
              if setup is not None else ())
    for seat in sorted(opponents):
        check()
        condition = dict(node_id=strategy["strategy_id"], seat=seat, position=positions[seat],
                         street=bound.state.street, action_history=strategy["action_history"],
                         effective_stack=min(remaining[hero],remaining[seat]))
        record = context["ranges"][str(seat)]
        if not isinstance(record, dict):
            raise RangeUnavailable("Invalid range entry for active seat")
        chosen, reason, count = _choose(record,condition,namespace,roster.get(str(seat)))
        tune = None
        if setup is not None:
            item = bound.provenance.get("history_evidence", {}).get(str(seat), {})
            if item.get("player_id") != roster.get(str(seat)):
                item = {"status": "IDENTITY_MISMATCH"}
            switches = setup.get("profile") is True, setup.get("route") is True
            tune = lambda weights: adjusted_weights(weights, board, seat, positions, prefix, item, switches,
                                                   bound.provenance["blinds"][1], check)
        combos, facts = _physical_rows(chosen, blocked, check, metrics, tune)
        ranges[seat] = combos
        audit[str(seat)] = dict(condition=condition, player_id=roster.get(str(seat)),
            source_type=namespace, source=chosen["source"], source_sha256=chosen["source_sha256"],
            version=chosen["version"], sample_count=count if reason=="AUDITED_ADJUSTMENT" else chosen.get("sample_count"),
            adjustment_sample_count=count, confidence=chosen.get("confidence","UNKNOWN"),
            adjustment_status=reason, range_kind=chosen["kind"], **facts)
    metrics["range_total_ms"]=(perf_counter_ns()-start)/1e6
    metrics["range_generation_ms"]=max(0.0,metrics["range_total_ms"]-metrics["blocker_ms"]-metrics["range_normalization_ms"])
    return ranges,audit


def evaluate_equity(bound, strategy, *, check, metrics, deadline, range_output=None, timing=None):
    start, cpu = perf_counter_ns(), thread_time_ns()
    ranges,audit = build_ranges(bound,strategy,check=check,metrics=metrics)
    if timing:
        timing.mark("T6")
    op = bound.provenance["equity_context"].get("options",{})
    if not isinstance(op,dict):
        raise RangeUnavailable("Invalid Equity calculation options")
    samples,seed=op.get("samples",2000),op.get("seed",0)
    if type(samples) is not int or not 1 <= samples <= 100000 or type(seed) is not int:
        raise RangeUnavailable("Invalid Equity sample count or seed")
    profile=EquityProfile()
    def interrupted():
        check()
        return False
    if timing:
        timing.mark("equity_started")
    try:
        result=equity(bound.state.visible_cards,ranges,method=op.get("method","auto"),
                      samples=samples,seed=seed,deadline=deadline,cancelled=interrupted,profile=profile)
    finally:
        metrics.update(equity_ms=profile.wall_seconds*1000,
                       equity_rank_ms=profile.rank_seconds*1000,
                       equity_weights_ms=profile.weight_seconds*1000,
                       equity_cumulative_builds=profile.cumulative_builds,
                       equity_sampling_attempts=profile.attempts,
                       equity_sampling_accepted=profile.accepted,
                       equity_sampling_collisions=profile.collisions,
                       equity_rank_evaluations=profile.rank_evaluations,
                       equity_conditional_draws=profile.conditional_draws,
                       equity_joint_states=profile.joint_states,
                       equity_joint_transitions=profile.joint_transitions,
                       equity_joint_build_ms=profile.joint_build_seconds*1000,
                       equity_joint_draw_ms=profile.joint_draw_seconds*1000,
                       range_equity_cpu_ms=(thread_time_ns()-cpu)/1e6,
                       range_equity_ms=(perf_counter_ns()-start)/1e6)
    hero=bound.hero_seat
    pool=result.pools[0]
    share=pool.shares[hero]
    win,tie=pool.win_probabilities[hero],pool.tie_probabilities[hero]
    if (result.trials<1 or sum(pool.shares.values()) != 1 or not 0 <= win <= share <= win+tie <= 1
            or set(pool.eligible) != set(ranges)):
        raise ValueError("Equity result failed probability or player coverage validation")
    check()
    if monotonic() >= deadline:
        raise TimeoutError("Range + Equity deadline elapsed")
    interval=pool.intervals95[hero] if pool.intervals95 is not None else (float(share),float(share))
    if range_output is not None:
        range_output.update(ranges)
    return audit,dict(status="COMPLETE", source_type=strategy["source_type"],
        scope="SHOWDOWN_EQUITY_ALL_ACTIVE_SEATS", win_probability=float(win),
        tie_probability=float(tie), equity=float(share), sample_count=result.trials,
        confidence_interval=interval,
        confidence_interval_method="HOEFFDING_95_EQUITY" if result.method=="sample" else "EXACT_POINT",
        computation_time_ms=metrics["equity_ms"], sampling_method=result.method, seed=result.seed,
        attempts=profile.attempts if result.method=="sample" else None,
        collisions=profile.collisions if result.method=="sample" else None)

