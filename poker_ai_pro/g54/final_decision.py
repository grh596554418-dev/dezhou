"""Final publication boundary for the offline decision worker."""
from dataclasses import asdict, dataclass
from math import fsum, isfinite
from random import Random
from time import perf_counter_ns

UNKNOWN = "UNKNOWN"
MINIMUM_EXPLOIT_CONFIDENCE = 0.5


@dataclass(frozen=True)
class FinalDecision:
    decision_id: str
    hand_id: str
    state_version: int
    decision_timestamp: str
    position: str
    hole_cards: list | str
    pot: int | str
    call_amount: int | str
    effective_stack: dict | str
    legal_actions: list
    recommended_action: str | None
    recommended_amount: dict | None
    baseline_strategy: dict
    exploit_adjustment: dict | str
    final_action_frequencies: dict | str
    action_ev: dict | str
    equity: dict | str
    confidence: dict
    strategy_quality: str
    range_quality: dict | str
    ev_completeness: str
    risk_status: str
    decision_status: str
    reasoning: dict
    computation_time: dict
    data_class: str
    evidence: dict
    demonstration_selection: dict | None


def _probability(value):
    return type(value) in (int, float) and isfinite(value) and 0 <= value <= 1


class DecisionQualityGate:
    def evaluate(self, result, state, bound, candidates, frequencies, selection):
        status = result["decision_status"]
        if status not in {"STRATEGY_MATCHED_INCOMPLETE", "EQUITY_COMPLETE_INCOMPLETE",
                          "EQUITY_NOT_READY", "EV_COMPARISON_COMPLETE"}:
            return str(status)
        if bound is None or result["ledger_status"] != "READY":
            return "LEDGER_NOT_READY"
        if (bound.state.hand_id, bound.state.revision) != (state.hand_id, state.revision):
            return "STALE_RESULT"
        if result["range_status"] != "COMPLETE":
            return "RANGE_NOT_AVAILABLE"
        if result["equity_status"] != "COMPLETE":
            return "EQUITY_NOT_READY"
        if result["ev_status"] != "COMPLETE":
            return "EV_INCOMPLETE"
        ev = result["ev"]
        if ev.get("river_sensitivity",{}).get("status")=="DECISION_SENSITIVE":
            return "DECISION_SENSITIVE"
        if state.street=="river" and result["data_class"]=="VERIFIED" and not ev.get("river_sensitivity"):
            return "RIVER_SENSITIVITY_NOT_VERIFIED"
        if ev.get("selection_eligible") is False:
            return "SQUID_UNITS_UNVERIFIED"
        strategy = result["strategy"]
        fusion = result.get("strategy_fusion", {})
        namespace = result["data_class"]
        if (strategy["source_type"] != namespace or ev["data_class"] != namespace
                or any(row["source_type"] != namespace for row in result["opponent_ranges"].values())):
            return "SOURCE_MISMATCH"
        if not candidates or {row["action_type"] for row in candidates.values()} != {
                action["action_type"] for action in result["legal_actions"]}:
            return "EV_INCOMPLETE"
        if not frequencies:
            return "NO_RELIABLE_RECOMMENDATION"
        if namespace == "DEMO":
            return "DEMO_ONLY"
        if namespace == "RESEARCH":
            return "RESEARCH_ONLY"
        if (namespace != "VERIFIED" or strategy["strategy_quality"] != "EXACT_SOLVER"
                or fusion.get("status") == "NO_RELIABLE_RECOMMENDATION"):
            return "NO_RELIABLE_RECOMMENDATION"
        # The fusion confidence measures exploit evidence. A baseline fallback currently
        # has no calibrated decision confidence and cannot clear formal publication.
        weight = fusion.get("confidence")
        if not _probability(weight) or weight < MINIMUM_EXPLOIT_CONFIDENCE:
            return "CONFIDENCE_BELOW_MINIMUM"
        if fusion.get("status") != "ADJUSTED" or fusion.get("ev_guard", {}).get("approved") is not True:
            return "NO_RELIABLE_RECOMMENDATION"
        if selection is None or (selection["action_type"], selection["target_amount"]) != (
                fusion.get("recommended_action"), fusion.get("recommended_amount")):
            return "NO_RELIABLE_RECOMMENDATION"
        return "DECISION_READY"


def finalize(result, state, bound, validate_amount, elapsed_ms):
    started = perf_counter_ns()
    strategy = result.get("strategy", {})
    fusion = result.get("strategy_fusion", {})
    ev = result.get("ev", {})
    legal = result["legal_actions"]
    by_type = {action["action_type"]: action for action in legal}
    candidates = {}
    selection = None
    frequencies = fusion.get("final_frequencies", UNKNOWN)
    valid_frequencies = None
    invalid_amount = False
    if bound is not None and ev:
        commit = bound.snapshot.street_contributions[bound.hero_seat - 1]
        for key, row in ev["actions"].items():
            try:
                action = by_type[row["action_type"]]
                target = row["target_amount"]
                validate_amount(action, target)
                cost = row["additional_cost"]
                if type(cost) is not int or cost != target - commit:
                    raise ValueError("Additional cost is inconsistent with the ledger")
            except (ValueError, KeyError):
                invalid_amount = True
                break
            if row["calculation_status"] != "COMPLETE" or row["probability_coverage"] != 1:
                candidates.clear()
                break
            candidates[key] = {field: row[field] for field in (
                "action_type", "target_amount", "additional_cost", "ev", "ev_fraction",
                "branch_count", "probability_coverage", "uncertainty", "action_source")}
            for field in ("chip_ev_fraction", "squid_ev_fraction", "squid_ev_unit",
                          "squid_ev_in_table_chips_fraction"):
                if field in row:
                    candidates[key][field] = row[field]
        if (isinstance(frequencies, dict) and frequencies and frequencies.keys() <= candidates.keys()
                and all(map(_probability, frequencies.values()))
                and abs(fsum(frequencies.values()) - 1) <= 1e-9):
            valid_frequencies = frequencies
            context = (result.get("input_snapshot") or {}).get("replay", {}).get("exploit_context")
            seed = context.get("selection_seed") if isinstance(context, dict) else None
            if type(seed) is int:
                keys = sorted(frequencies)
                chosen = Random(seed).choices(keys, [frequencies[key] for key in keys])[0]
                selection = dict(candidate_id=chosen, **candidates[chosen])
    status = ("ILLEGAL_ACTION" if invalid_amount else
              DecisionQualityGate().evaluate(result, state, bound, candidates, valid_frequencies, selection))
    if invalid_amount:
        candidates.clear()
        valid_frequencies = None
    recommendation = selection if status == "DECISION_READY" else None
    demo = selection if status == "DEMO_ONLY" else None
    amount = ({key: recommendation[key] for key in ("target_amount", "additional_cost")}
              | {"unit": "TABLE_CHIPS", "target_basis": "STREET_TOTAL"}) if recommendation else None
    usable = bound is not None and result["ledger_status"] == "READY" and status not in {
        "STALE_RESULT", "CALCULATION_TIMEOUT", "CALCULATION_CANCELLED", "LOG_WRITE_FAILED"}
    pot = state.pot if usable else UNKNOWN
    call = by_type.get("CALL", {}).get("additional_cost", 0 if "CHECK" in by_type else UNKNOWN) if usable else UNKNOWN
    odds = call / (pot + call) if type(call) is int and type(pot) is int and pot + call > 0 else UNKNOWN
    equity = result.get("equity", UNKNOWN)
    baseline = {"solver_frequencies": strategy.get("action_frequencies", UNKNOWN),
                "candidate_frequencies": fusion.get("baseline_action_frequencies", UNKNOWN),
                "model_ev": fusion.get("baseline_ev", UNKNOWN)}
    confidence = {"exploit_weight": fusion.get("confidence", UNKNOWN),
                  "formal_minimum_exploit_weight": MINIMUM_EXPLOIT_CONFIDENCE,
                  "equity_interval": equity.get("confidence_interval", UNKNOWN) if isinstance(equity, dict) else UNKNOWN}
    range_quality = fusion.get("range_quality", result.get("opponent_ranges", UNKNOWN))
    best = ev.get("ev_best_candidates", UNKNOWN) if candidates else UNKNOWN
    reasoning = {
        "牌力及权益": equity.get("equity", UNKNOWN) if isinstance(equity, dict) else UNKNOWN,
        "即时底池赔率": odds,
        "对手范围依据": result.get("opponent_ranges", UNKNOWN),
        "基线行动频率": baseline["solver_frequencies"],
        "模型最高EV候选": best,
        "剥削调整理由": fusion.get("reason", UNKNOWN),
        "置信度": confidence,
        "不确定性": {"quality_gate": status, "upstream_reason": result.get("fusion_reason") or result.get("failure_reason"),
                 "ev_scope": ev.get("scope", UNKNOWN), "adjusted_model_ev": fusion.get("adjusted_ev", UNKNOWN)},
    }
    model = FinalDecision(
        result["decision_id"], result["hand_id"], result["state_version"], result["timestamp"] or UNKNOWN,
        bound.position if usable else UNKNOWN, list(state.hero_cards) if usable else UNKNOWN, pot, call,
        strategy.get("effective_stack", UNKNOWN), legal if usable else [],
        recommendation["action_type"] if recommendation else None, amount, baseline,
        fusion.get("exploit_adjustment", UNKNOWN) if valid_frequencies else UNKNOWN,
        valid_frequencies or UNKNOWN, candidates or UNKNOWN, equity, confidence,
        strategy.get("strategy_quality", UNKNOWN), range_quality, result["ev_status"],
        "FORMAL_ELIGIBLE" if recommendation else "FORMAL_BLOCKED", status, reasoning,
        {"worker_before_finalization_ms": elapsed_ms, "selector_ms": (perf_counter_ns() - started) / 1e6},
        result["data_class"], {"input_snapshot_hash": result["input_snapshot_hash"],
        "strategy_version": result["strategy_version"], "strategy_source": result["strategy_source"],
        "strategy_source_hash": strategy.get("source_hash", UNKNOWN), "ev_model_sha256": ev.get("model_sha256", UNKNOWN),
        "node_path": strategy.get("node_path", UNKNOWN), "selection_basis": fusion.get("selection_basis", UNKNOWN)}, demo)
    return asdict(model)


