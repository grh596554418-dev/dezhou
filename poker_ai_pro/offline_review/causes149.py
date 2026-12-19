"""Separate evidence channels for a verified panel decision; no new ranking."""
from ..confidence76 import eligible_prices


def explain(data,audit,review):
    s = review["stability110"]
    i = s["lead"]
    base = data["baseline"]
    risk = base.get("sampling_risk") or {}
    scenario = audit.get("scenario100") or {}
    pressure = scenario.get("pressure") or {}
    sample = s["sampling"]
    profile = base.get("calibration77") or {}
    selected = review["candidates"][i]
    sources = []
    labels = []
    def add(code,label):
        sources.append(code)
        labels.append(label)
    status = sample["status"]
    if status in ("unavailable","inconsistent"):
        add("unmeasured","缺少可核对的配对样本")
    elif status=="no_variation" or sample.get("no_variation"):
        add("rare","部分路径未见波动，罕见结果仍不确定")
    if status=="overlap":
        add("sampling","同牌配对区间仍重叠")
    if status=="behind":
        add("neutral_cost","中性配对区间显示主选存在机会损失")
    if scenario.get("sensitive"):
        cause = {"speed":"获鱼速度","response":"对手继续频率","either":"两个因素均可单独改变排序",
                 "ties":"并列分化","joint_additive":"两因素共同作用","interaction":"两因素交互"}
        add("model","情景分歧涉及"+cause.get(scenario.get("primary"),"多个假设"))
    if (pressure.get("actual") or {}).get("switch"):
        add("applied_stress","已采用的大额压力列改变主选")
    if (pressure.get("full") or {}).get("switch") and not (pressure.get("actual") or {}).get("switch"):
        add("comparison_only","仅全量压力对照改变主选，未采用")
    if review["policy_changed"]:
        add("objective","按混合策略占比选择的动作与中性最高项不同")
    # Exposure is separate from the reasons. Use existing reviewed effective
    # prices, never infer exposure from an opponent-unmatchable overhang.
    exposed = []
    if risk:
        eligible = eligible_prices(risk["plans"],risk["deep_prices"])
        for j,price in enumerate(risk["deep_prices"]):
            jam = risk["plans"][j][0]=="ALL_IN" and price["effective_increase"]>0
            if eligible[j] or jam:
                exposed.append(j)
    relevant = {i,*review["total_leads"]}
    for col in scenario.get("columns",()):
        relevant.update(col["leads"])
    if risk:
        relevant.update((risk["original_lead"],risk["full_lead"]))
    high = sorted(relevant.intersection(exposed))
    lines=["不确定性来源 · "+("。".join(labels) if labels else
            "当前证据未显示排序冲突，仍受范围假设限制。")]
    if high:
        lines.append("高风险候选进入过首位，建议另用独立样本复核。")
    if profile:
        lines.append(f"本街模拟对手响应 · 个体或群体校准 {profile.get('blended_uses',0)} 次，"
                     f"通用估计 {profile.get('generic_uses',0)} 次。次数不代表历史手数。")
    return dict(sources=sources,high_risk=high,lead=i,selected=selected["plan"],
                model_source=scenario.get("primary"),sampling=status,
                calibration_reason=profile.get("fallback_reason"),exposure_checked=bool(risk)),lines
