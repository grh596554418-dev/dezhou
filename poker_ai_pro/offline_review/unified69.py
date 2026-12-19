"""Choose one display result for the simulator. Never pool model EV scales."""
from math import isfinite

from ..confidence76 import confidence
from . import review95, squid_ui79, theory81

LABELS = {"CALL":"跟注到", "BET":"下注到", "RAISE":"加到", "ALL_IN":"全下到",
          "CHECK":"过牌", "FOLD":"弃牌"}


def formal_label(result):
    final = result.get("final_decision") or {}
    if not isinstance(final,dict):
        return None
    action = final.get("recommended_action")
    amount = final.get("recommended_amount")
    if (final.get("decision_status") != "DECISION_READY" or final.get("risk_status") != "FORMAL_ELIGIBLE"
            or final.get("data_class") != "VERIFIED" or final.get("strategy_quality") != "EXACT_SOLVER"
            or not isinstance(action,str) or action not in LABELS or result.get("selected_action") != action
            or not isinstance(amount,dict)):
        return None
    target = amount.get("target_amount")
    if (type(target) is not int or type(result.get("selected_amount")) is not int
            or result["selected_amount"]!=target or target<0
            or (target==0)!=(action in ("CHECK","FOLD"))):
        return None
    if theory81.full_record(result) and not theory81.bound_exact(result):
        return None
    suffix = "" if target==0 else f" {target}"
    return f"正式策略 | {LABELS[action]}{suffix}"


def verified_menu(result):
    action,target=result["selected_action"],result["selected_amount"]
    menu=result.get("legal_actions")
    if not isinstance(menu,(list,tuple)):
        return False
    for row in menu:
        if (not isinstance(row,dict) or row.get("action_type")!=action
                or row.get("legality_status")!="VERIFIED" or row.get("rejection_reason")):
            continue
        lo,hi,step=row.get("min_amount"),row.get("max_amount"),row.get("step")
        fixed=row.get("target_amount")
        if (all(type(x) is int for x in (lo,hi,step)) and 0<=lo<=target<=hi and step>0
                and (target-lo)%step==0 and (fixed is None or type(fixed) is int and fixed==target)):
            return True
    return False


def empty(status,text):
    return dict(status=status,source="none",actions=[],text=text)


def formal(result,enabled):
    if enabled is not True:
        return None
    text=formal_label(result)
    if not text or not verified_menu(result):
        return None
    action=dict(action=result["selected_action"],target=result["selected_amount"])
    matched=theory81.full_record(result)
    if matched:
        text=text.replace("正式策略 |","正式策略 | A 精确策略已匹配 ·")
    label="A 精确策略已匹配" if matched else "正式策略 · 旧接口"
    detail=("当前手牌、版本、输入摘要和合法动作均已核对。精确性仅适用于匹配的策略模型。"
            if matched else "仅有旧版最终准入标记，缺少完整局面匹配证据。")
    return dict(status="ready",source="formal",level="A" if matched else None,method="verified_solver",
                exact_bundle="matched" if matched else "legacy_unbound",actions=[action],text=text,
                theory81=dict(kind="exact" if matched else "legacy_formal",label=label,detail=label+" · "+detail),
                evidence=result["final_decision"].get("evidence"))


def _reserve_change(data, lead):
    """Describe a recorded policy switch only. Never re-solve or relabel it."""
    base = data["baseline"]
    paired = data["paired71"]
    report = paired["adaptive97"]
    risk = report.get("risk100")
    if (not isinstance(risk,dict) or risk.get("triggered") is not True
            or risk.get("level") != "B" or risk.get("overlap") is not True
            or base.get("level") != "B" or base.get("method") != "restricted_maximin"):
        return None
    try:
        stored = base["sampling"]["adaptive97"]
        start, end = risk["checkpoint"], risk["endpoint"]
        penultimate, last = report["trace"][-2:]
        previous, target = risk["policy"]
        winner = base["sampling_risk"]["lead"]
        if (type(start) is not int or type(end) is not int or not 0 < start < end
                or not (end == data["samples"] == paired["samples"] == report["samples"] == stored["samples"])
                or stored["risk100"] != risk or stored["trace"] != report["trace"]
                or penultimate["samples"] != start or penultimate["next_samples"] != end
                or last["samples"] != end or last["next_samples"] is not None
                or type(winner) is not int or not 0 <= winner < len(base["actions"])
                or type(target) is not int or target < 0 or [previous,target] not in paired["plans"]):
            return None
        before = ("CHECK" if previous=="CHECK_FREE" else previous, target)
        after = (lead["action"], lead["target"])
        if (before == after or before[0] not in LABELS or after[0] not in LABELS
                or list(before) not in base["actions"]
                or type(after[1]) is not int or after[1] < 0 or base["actions"][winner] != list(after)):
            return None
    except (KeyError, TypeError, ValueError, IndexError):
        return None
    def label(action, amount):
        return LABELS[action] if action in ("CHECK","FOLD") else f"{LABELS[action]} {amount}"
    return (f"稳健首选已改变 · 追加前（{start} 次）{label(*before)}"
            f" → 追加后（{end} 次）{label(*after)}")


def estimate(data,formatter,*,require_verified=False,snapshot=None):
    """Legacy presentation callers may pass partial rows. Real training opts into independent checks."""
    audit=None
    if require_verified or (isinstance(data.get("baseline"),dict) and "verify81" in data["baseline"]):
        audit=theory81.check(data,require_baseline=True,snapshot=snapshot)
        if theory81.rejected(audit):
            return theory81.failure(audit)
        data=dict(data,baseline=dict(data["baseline"],verify81=audit))
    rows=data.get("actions") or []
    def missing():
        detail=squid_ui79.missing_text(data)
        return dict(empty("missing_total","模拟下注建议："+detail),level="blocked",verify81=audit,
                    theory81=dict(kind="blocked",label="缺少结算信息",detail=detail))
    if not rows:
        return empty("no_actions","模拟下注建议：没有可比较的动作")
    if any(row.get("total_ev") is None for row in rows):
        return missing()
    if any(type(row["total_ev"]) not in (float,int) or not isfinite(row["total_ev"]) for row in rows):
        return empty("invalid_total","模拟下注建议：总 EV 无效")
    _,ranked_rows=ranked(data)
    # Screen for overlap against every alternative, including those outside
    # the three shown. Marginal Monte Carlo bars do not bound model error.
    lead=ranked_rows[0]
    try:
        comparison=review95.build(data,audit,lead)
    except (KeyError,ValueError,TypeError,IndexError,ArithmeticError):
        return theory81.failure(dict(status="rejected",reason="ev_ranking95",method=(audit or {}).get("method"),
                                     detail="界面主选与结算复核不符。"))
    if data.get("squid_view79") and not data["squid_view79"]["valid"]:
        return missing()
    squid=(squid_ui79.build(data,lead,snapshot) if comparison and snapshot is not None else
           data.get("squid_view79") or squid_ui79.build(data,lead))
    if squid:
        if not squid["valid"]:
            return missing()
        data=dict(data,squid_view79=squid)
    others=[r for r in rows if r is not lead]
    known=all(type(r.get("mc95")) in (int,float) and isfinite(r["mc95"]) and r["mc95"]>=0 for r in rows)
    overlap=any(lead["total_ev"]-r["total_ev"]<=lead["mc95"]+r["mc95"] for r in others) if known else None
    pairing=data.get("paired71")
    if pairing and pairing.get("samples")==data.get("samples") and type(pairing.get("overlap")) is bool:
        overlap=pairing["overlap"]
    base=data.get("baseline") or {}
    robust=base.get("method")=="restricted_maximin"
    changed=robust and lead["total_ev"]<max(r["total_ev"] for r in rows)-1e-8
    # A tie can leave a common winner across all assumptions. Compare every
    # candidate, including rows outside the displayed top three.
    sensitive=None
    matrix=base.get("payoff")
    if (robust and base.get("level")=="B"
            and isinstance(matrix,(list,tuple)) and len(matrix)==len(rows)
            and all(isinstance(row,(list,tuple)) and row and len(row)==len(matrix[0])
                    and all(type(v) in (int,float) and isfinite(v) for v in row)
                    for row in matrix)):
        # Keep original scenario sensitivity separate from sampling risk.
        risk=base.get("sampling_risk")
        if risk:
            matrix=[row[:risk["scenario_count"]] for row in matrix]
        maxima=list(map(max,zip(*matrix)))
        sensitive=not any(all(best-v<=1e-8 for best,v in zip(maxima,row)) for row in matrix)
    stability=confidence(rows,base,overlap,sensitive,changed)
    theory=theory81.describe(data,audit)
    text=formatter(dict(data,confidence=stability) if stability else data)
    if pairing and pairing.get("adaptive97"):
        from ..adaptive97 import describe
        warning=_reserve_change(data,lead) if robust else None
        if warning:
            text+="\n"+warning
        summary=describe(data)
        if summary:
            text+="\n"+summary
    if changed:
        text+="\n稳健策略首选与默认情景 EV 最高项不同"
    if overlap:
        text+="\n\u62bd\u6837\u8bef\u5dee\u8303\u56f4\u91cd\u53e0\uff0c\u9996\u9009\u6392\u5e8f\u53ef\u80fd\u53d8\u5316"
    if sensitive:
        detail=(audit or {}).get("scenario100") or {}
        switch=detail.get("switch") or (stability or {}).get("switches",{}).get("scenario")
        text+=(" · " if changed or overlap else "\n")+"情景假设变化可能改变首选"+{
            "action":"动作","size":"金额"}.get(switch,"动作或金额")
        if detail.get("primary") in review95.REASONS:
            text+="（"+review95.REASONS[detail["primary"]]+"）"
    return dict(status="ready",source="estimate",text=text,sampling_overlap=overlap,criterion_changed=changed,
                theory81=theory,verify81=audit,**({"ev95":comparison} if comparison else {}),
                scenario_sensitive=sensitive,confidence=stability,
                level=base.get("level"),method=base.get("method") if robust or base.get("level")=="C" else "range_enumeration" if data.get("enumeration") else "paired" if pairing else "marginal",
                samples=data.get("samples"),
                actions=[{k:r[k] for k in ("action","target","total_ev","policy_weight","stress_min") if k in r} for r in ranked_rows])


def ranked(result):
    rows=result["actions"]
    metric="chip_ev" if any(row["total_ev"] is None for row in rows) else "total_ev"
    if (result.get("baseline") or {}).get("method")=="restricted_maximin":
        return metric,sorted(rows,key=lambda r:(r["policy_weight"],r["stress_min"],r[metric],r["action"]=="CHECK"),reverse=True)[:3]
    # On an exact tie, preserve the option to see the next card for free.
    return metric,sorted(rows,key=lambda row:(row[metric],row["action"]=="CHECK"),reverse=True)[:3]
