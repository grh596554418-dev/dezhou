"""An additional finite-game stress for paired sampling uncertainty.

Keep every modeled payoff column intact. Stress all actions for diagnosis
and only deep, matchable increases in the displayed policy. The penalty
uses the error of a paired difference from the original reference plan.
Model error and rare outcomes absent from the draws remain out of scope.
"""
from math import isclose, isfinite


def pressure(matrix, plans, reference, pairing):
    """Return same-scale stress values and a reproducible column audit."""
    raw = [tuple(x) for x in pairing.get("plans", plans)]
    if (len(set(raw)) != len(raw) or reference not in raw
            or len(matrix) != len(plans) or not set(plans) <= set(raw)):
        raise ValueError("Missing paired action or original reference")
    ref = raw.index(reference)
    critical = pairing.get("critical")
    if type(critical) not in (float, int) or not isfinite(critical) or critical <= 0:
        raise ValueError("Invalid paired critical value")
    contrasts = {ref: (0., 0.)}
    for row in pairing["pairs"]:
        i,j = row["i"],row["j"]
        if ref not in (i,j):
            continue
        k,delta = (j,-row["delta"]) if i == ref else (i,row["delta"])
        if k in contrasts or not 0 <= k < len(raw):
            raise ValueError("Invalid paired reference index")
        contrasts[k] = delta,row["se"]
    series,errors,penalties,indices = [],[],[],[]
    for plan,payoffs in zip(plans,matrix,strict=True):
        index = raw.index(plan)
        if index not in contrasts:
            raise ValueError("Missing paired contrast")
        delta,se = contrasts[index]
        if (not isfinite(se) or se < 0 or not isfinite(delta)
                or not isclose(delta,payoffs[0],abs_tol=1e-6,rel_tol=1e-10)):
            raise ValueError("Paired observations do not match the neutral column")
        deduction = critical * se
        value = payoffs[0] - deduction
        if not isfinite(value):
            raise ValueError("Non-finite paired pressure")
        series.append(value)
        errors.append(se)
        penalties.append(deduction)
        indices.append(index)
    audit = dict(scenario_count=len(matrix[0]), method="paired_reference_stress",
                 formula="neutral - critical * paired_se_against_reference",
                 reference=list(reference), reference_index=ref, plan_indices=indices,
                 plans=[list(p) for p in plans], paired_se=errors, full_deduction=penalties,
                 critical=critical, samples=pairing["samples"], sampling_method=pairing["method"],
                 overlap=pairing.get("overlap"), assumption="Sampling stress only. Model bias and unseen paths excluded.")
    for key in ("groups","group_size"):
        if key in pairing:
            audit[key] = pairing[key]
    return series,audit


def eligible_prices(plans, prices):
    """Same exposure test for a matched raise, overbet and effective jam."""
    if not prices or len(prices) != len(plans):
        raise ValueError("Missing effective prices for sampling stress")
    mask = []
    for (kind,_),price in zip(plans,prices,strict=True):
        delta,pot,bb = (price.get(k) for k in ("effective_increase","pot","bb"))
        if (not all(type(v) is int for v in (delta,pot,bb))
                or delta < 0 or pot <= 0 or bb not in (4,6)):
            raise ValueError("Invalid deep price")
        mask.append(kind in ("RAISE","BET","ALL_IN") and delta >= 40*bb and delta >= 2*pot)
    return mask


def leader(rows, matrix, solution):
    """Use the same ordering as the panel when comparing two solved games."""
    return max(range(len(rows)), key=lambda i: (solution["policy"][i],
        min(matrix[i]),matrix[i][0],rows[i]["action"]=="CHECK"))


def confidence(rows, base, overlap, sensitive, changed):
    """Summarise observed stability in the restricted model."""
    if base.get("level") == "C":
        return dict(label="高度不确定",reasons=["求解校验未通过"])
    if base.get("method") == "conditional_enumeration":
        return dict(label="较稳定",reasons=["给定范围内已枚举"])
    risk = base.get("sampling_risk")
    if not risk or base.get("method") != "restricted_maximin":
        return None
    before,after,full = risk["original_lead"],risk["lead"],risk["full_lead"]
    def winners(values):
        best = max(values)
        return {rows[i]["action"] for i,v in enumerate(values) if best-v <= 1e-8}

    neutral = max(range(len(rows)),key=lambda i: (rows[i]["total_ev"], rows[i]["action"]=="CHECK"))
    all_in = any(rows[i]["action"]=="ALL_IN" for i in (neutral,before,after,full))
    # Preserve tied optima: changing the winning size need not change the
    # action type. Include original columns and candidates beyond the top 3.
    switches = {}
    reasons = []
    if risk["changed"]:
        switches["pressure"] = "action" if rows[before]["action"] != rows[after]["action"] else "size"
        reasons.append("抽样压力改变首选")
    if risk["full_changed"]:
        switches["full_pressure"] = "action" if rows[before]["action"] != rows[full]["action"] else "size"
        if full != after:
            reasons.append("全量压力对照首选不同")
    if sensitive:
        modeled = [row[:risk["scenario_count"]] for row in base["payoff"]]
        common = set.intersection(*(winners(col) for col in zip(*modeled)))
        switches["scenario"] = "size" if common else "action"
        reasons.append("情景首选不同")
    if overlap:
        reasons.append("抽样区间重叠")
    if changed:
        top = winners([row["total_ev"] for row in rows])
        switches["neutral"] = "size" if rows[after]["action"] in top else "action"
        reasons.append("与中性首选不同")
    missing = overlap is None or sensitive is None
    if missing:
        reasons.append("比较证据不全")
    severe = missing or "action" in switches.values() or (all_in and overlap)
    return dict(label="高度不确定" if severe else "存在分歧" if reasons else "较稳定",
                reasons=reasons, switches=switches, all_in_contender=all_in, risk_changed=risk["changed"],
                original_lead=before,lead=after,full_lead=full,neutral_lead=neutral,
                effective_samples=base.get("min_effective_samples"))
