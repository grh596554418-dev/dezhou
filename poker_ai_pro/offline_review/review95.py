"""Explain a verified EV comparison without changing the decision ranking."""

from math import isfinite


LABELS = {"CALL":"跟注到", "BET":"下注到", "RAISE":"加到", "ALL_IN":"全下到",
          "CHECK":"过牌", "FOLD":"弃牌"}


def _name(r):
    if r["plan"] == "CHECK_FREE":
        return "过牌后不再投入"
    action = r["action"]
    return LABELS[action] if action in ("CHECK","FOLD") else f"{LABELS[action]} {r['target']}"


def _gap(n):
    if n <= 1e-8:
        return "0"
    return "不足 0.01" if n < .01 else f"{n:.2f}"


REASONS = {"response":"对手响应", "speed":"获鱼速度", "either":"两因素均可单独改变排序",
           "joint_additive":"两因素合计", "interaction":"两因素交互", "ties":"并列项分化"}


def _contrast(d, rows):
    if d["primary"]=="ties":
        return "原始情景的并列最优项分化，没有一项在全部情景中同时最优。"
    def name(i):
        return _name(rows[i])
    if d["strongest"] is not None:
        pair = d["conflicts"][d["strongest"]]
        col = d["columns"][pair["column"]]
        condition = f"对手继续与弃牌的比值 ×{col['odds']:g}"
        if col["speed"]!=1:
            condition += f"，未来获鱼速度 ×{col['speed']:g}"
        return (f"情景分歧示例 · {condition} · {name(pair['after'])}减{name(pair['before'])}的 EV 差"
                f"从中性 {pair['neutral_delta']:+.2f} 变为 {pair['gap']:+.2f}。")
    pressure = d["pressure"]
    if pressure:
        for key, title in (("actual","大额下注压力"),("full","全量压力对照")):
            change = pressure[key]
            if change["switch"]:
                return (f"{title} · 矩阵主选由{name(pressure['original'])}变为{name(change['lead'])}，"
                        f"后者减前者的中性 EV 差为 {change['neutral_delta']:+.2f}。")
    return None


def build(data, audit, lead):
    """Use full action order, including tied or unshown candidates."""
    check = (audit or {}).get("ev95")
    if not check:
        return None
    rows = data["actions"]
    robust = audit["method"] == "restricted_maximin"
    enum = check["method"] == "conditional_enumeration"
    squid = check["game"] == "classic-squid"
    p, c, t = (check[k] for k in ("leader_policy","leader_chip","leader_total"))
    if (check["status"] != "verified" or rows[p] is not lead
            or c not in check["chip_leads"] or t not in check["total_leads"]
            or check["policy_changed"] != (p not in check["total_leads"])):
        raise ValueError("Choice disagrees with EV review")
    free = data.get("future72",{}).get("check_comparison",{}).get("selected") == "no_invest"
    candidates = []
    for i, r in enumerate(rows):
        row = {k:r[k] for k in ("action","target","chip_ev","squid_ev","total_ev",
                                  "policy_weight","stress_min") if k in r}
        row.update(index=i, plan="CHECK_FREE" if free and r["action"] == "CHECK" else r["action"])
        candidates.append(row)
    ev = dict(check, candidates=candidates, criterion=audit["method"])
    selected = candidates[p]
    label = "矩阵实际主选" if robust else "河牌枚举主选" if enum else "条件估算主选"
    title = "经典鱿鱼" if squid else "普通局"
    leaders = []
    for prefix, field, indices, gap in (
            ("纯筹码最高","chip_ev",check["chip_leads"],check["chip_gap"]),
            ("中性总 EV 最高","total_ev",check["total_leads"],check["total_gap"])):
        if not isfinite(gap) or gap < 0:
            raise ValueError("Invalid neutral gap")
        names = "、".join(_name(candidates[i]) for i in indices)
        high = max(r[field] for r in candidates)
        leaders.append(f"{prefix} · {names} · {high:+.2f} · 比主选高 {_gap(gap)}")
    allocation = f" · 策略占比 {selected['policy_weight']:.1%}" if robust else ""
    lines = [f"{title} · 同一局面排序复盘（单位为筹码）",
             f"{label} · {_name(selected)}{allocation}", *leaders]
    if squid:
        lines.append(f"主选中性分解 · 筹码 {selected['chip_ev']:+.2f} · 鱿鱼 {selected['squid_ev']:+.2f}"
                     f" · 合计 {selected['total_ev']:+.2f}，鱿鱼部分已计入一次。")
        lines.append("计入鱿鱼后，中性领先项"+("改变。" if check["changed"] else "有重合。")+
                     "纯筹码列沿用同一组行动和范围，仅移除鱿鱼转移。")
    else:
        lines.append("普通局仅按筹码结算，纯筹码与中性总 EV 一致。")
    if robust:
        lines.append("矩阵按策略占比选择主选，"+("与中性总 EV 最高项不同。" if check["policy_changed"]
                                               else "主选也在中性最高项中。"))
    lines.append("差距只比较中性情景下的动作估算，实际收益仍有不确定性。")
    if audit.get("scenario100"):
        example = _contrast(audit["scenario100"], candidates)
        if example:
            lines.append(example)
    from .. import jam173
    study = jam173.summary(data["baseline"])
    if study:
        ev["jam173"] = study
        lines.append(jam173.describe(study,candidates,_name))
    from . import stability110
    report = stability110.analyze(data,candidates,p,audit.get("scenario100"))
    lines.extend(stability110.describe(report,candidates,_name))
    ev["stability110"] = report
    from . import causes149
    ev["causes149"], reasons = causes149.explain(data,audit,ev)
    lines.extend(reasons)
    from . import collapse151
    collapse151.attach(data,audit,ev,lines)
    from . import postflop153
    postflop153.attach(data,audit,ev,lines,_name)
    from . import sidepots154
    sidepots154.attach(data,ev,lines)
    from . import independent155
    independent155.attach(data,ev,lines)
    return dict(ev, detail="\n".join(lines))
