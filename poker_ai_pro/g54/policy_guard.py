"""Compare a history-conditioned policy against the baseline across audited EV models."""
from dataclasses import replace
from math import isfinite

from .ev_pipeline import EVIncomplete, evaluate_ev
from .exploit import FusionUnavailable, _base, confidence
from .strategy.sqlite_lookup import digest, encode
from .range_equity import RangeUnavailable, build_ranges


def policy_comparison(baseline, adjusted, policy, proposal, scenarios, minimum=0):
    """Use the same model assumptions for both policies within each comparison."""
    if (not policy or not proposal or not isinstance(minimum, (float, int))
            or not isfinite(minimum) or minimum < 0):
        return dict(status="UNDECIDED", reason="Reference or proposal not available", scenarios=[])
    comparisons = []
    for name, values in [("baseline_distribution", baseline), ("adjusted_distribution", adjusted), *scenarios]:
        if (values is None or not set(policy) <= values.keys() or proposal not in values
                or any(not isfinite(values[key]) for key in set(policy) | {proposal})):
            return dict(status="BASELINE_FALLBACK", reason=f"Audited EV unavailable in {name}",
                        scenarios=comparisons)
        base = sum(weight*values[key] for key, weight in policy.items())
        alternative = values[proposal]
        comparisons.append(dict(name=name, baseline_ev=base, proposal_ev=alternative,
                                advantage=alternative-base, action_ev=values))
    if not scenarios:
        return dict(status="BASELINE_FALLBACK", reason="No independently reviewed response alternative",
                    scenarios=comparisons)
    guard = min(row["advantage"] for row in comparisons)
    return dict(status="APPROVED" if guard > minimum else "BASELINE_FALLBACK",
                reason="All audited EV advantages clear the threshold" if guard > minimum else
                       "EV advantage reverses or fails the minimum in an audited scenario",
                scenarios=comparisons, minimum_advantage=guard)


def ev_values(ev):
    return {action: row["ev"] for action, row in ev["actions"].items()} if ev else None


def guard_ranges(bound, strategy, legal, adjusted, audit, context, cfg, *, check, metrics, adjusted_ranges):
    """Keep the current observed route fixed; compare only the effect of historical conditioning."""
    config = bound.provenance["range_conditioning"]
    proof = dict(bound.provenance, range_conditioning=dict(config, profile=False))
    before = replace(bound, provenance=proof)
    alternatives = cfg.get("alternatives", [])
    active_models = [model for row in audit.values()
                     for model in row.get("conditioning", {}).get("calibrated_models", {}).values()]
    try:
        base_ranges, base_audit = build_ranges(before, strategy, check=check, metrics=metrics)
        nominal = evaluate_ev(before, legal, strategy, base_ranges, base_audit, context, check=check, metrics=metrics)
    except (EVIncomplete, RangeUnavailable) as exc:
        return dict(status="UNDECIDED", reason=f"Baseline EV unavailable: {exc}", scenarios=[]), None, {}
    try:
        _, mix = _base(strategy, nominal)
    except FusionUnavailable:
        candidate = min(nominal["ev_best_candidates"]) if strategy["source_type"] == "DEMO" else None
        mix = {candidate: 1.0} if candidate else {}
    if not mix or not nominal.get("selection_eligible", False):
        return dict(status="UNDECIDED", reason="No eligible baseline strategy or settlement units",
                    scenarios=[]), nominal, mix
    proposal = min(adjusted["ev_best_candidates"])
    recorded = []
    models_seen = {nominal["model_sha256"], adjusted["model_sha256"]}
    for alternative in alternatives:
        check()
        name = alternative.get("name", "unnamed alternative")
        try:
            scenario = alternative["ev_context"]
            fingerprint = digest(encode({key: scenario.get(key) for key in ("sizes", "settlement", "trees")}))
            if fingerprint in models_seen:
                continue
            models_seen.add(fingerprint)
            ev = evaluate_ev(bound, legal, strategy, adjusted_ranges, audit, scenario, check=check, metrics=metrics)
        except (EVIncomplete, KeyError, ValueError):
            check()
            ev = None
        recorded.append((name, ev_values(ev) if ev and ev.get("selection_eligible") else None))
    result = policy_comparison(ev_values(nominal), ev_values(adjusted) if adjusted.get("selection_eligible") else None,
                               mix, proposal, recorded, cfg.get("minimum_advantage_chips", 0))
    result.update(proposal=proposal, baseline_frequencies=mix, baseline_source=strategy["solver_source"],
                  baseline_strategy_id=strategy["strategy_id"], baseline_model=nominal["model_sha256"],
                  adjusted_model=adjusted["model_sha256"],
                  baseline_ranges={seat: row.get("conditioning", {}).get("weights", [])
                                   for seat, row in base_audit.items()})
    result["confidence"] = min((confidence(dict(model, status="ESTIMATED", change_status="NORMAL"),
                                            model["calibration"], 12, 1.0) for model in active_models), default=0.)
    return result, nominal, mix
