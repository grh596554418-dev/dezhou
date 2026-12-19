"""Read-only Chinese presentation of the training engine's response audit."""
from .unified69 import ranked
from .confidence147 import describe

WAITING = "等待本手的策略依据。"
STREETS = {"preflop":"翻前","flop":"翻牌","turn":"转牌","river":"河牌"}
LEVELS = {"same_size":"同尺寸档","same_count":"同人数","same_prior_call":"同跟注情况",
          "same_position":"同位置","exact_depth":"同筹码深度"}
REASONS = {"identity_unconfirmed":"身份未确认","insufficient_hands":"匹配手数不足",
           "no_independent_peers":"缺少独立群体对照","time_unknown":"记录时间不明",
           "time_conflict":"记录时间冲突","insufficient_prefix":"前期验证样本不足",
           "source_overlap":"剔除与留出集同源的记录后训练手数不足",
           "no_holdout_gain":"留出验证未改善","no_history":"未接入历史库",
           "no_eligible_samples":"无合格历史样本","no_eligible_response":"本街无匹配响应机会",
           "no_supported_context":"各情境证据不足"}
SIZES = {"<=half":"不超过半池","<=pot":"超过半池至一池",">pot":"超过一池"}
DEPTHS = {"<=40bb":"不超过40BB","<=100bb":"超过40至100BB",">100bb":"超过100BB"}


def _selected(result):
    rows = result.get("actions")
    if not rows or any(r.get("total_ev") is None for r in rows):
        return None
    lead = ranked(result)[1][0]
    kind = lead["action"]
    check = (result.get("future72") or {}).get("check_comparison",{})
    if kind == "CHECK" and check.get("selected") == "no_invest":
        kind = "CHECK_FREE"
    return kind,lead["target"]


def _uses(row, selected):
    # An unselected check plan can also have simulated responses.
    actions = row.get("action_uses") or []
    included = [x for x in actions if x.get("included")]
    total = sum(x["uses"] for x in included) if actions else row["simulated_uses"]
    lead = sum(x["uses"] for x in included if (x["action"],x["target"]) == selected)
    return total,lead


def _layer(row, name, *, compact=False):
    label = "个人" if name=="personal" else "群体"
    level = row.get("chosen_"+name)
    if not level:
        code = row.get(name+"_reason")
        reason = REASONS.get(code,"证据不足")
        available = row.get(name+"_available_hands")
        if available is not None and code!="identity_unconfirmed":
            reason += f"（{available}手可匹配）"
        return label+reason if compact else label+"未采用 · "+reason
    counts = row[name]
    n = counts["opportunities"]
    hands = row[name+"_hands"]
    matched = LEVELS.get(level,"匹配层级未知")
    text = f"{label}{n}次/{hands}手 · {matched}"
    if compact:
        return text
    weight = row["personal_weight" if name=="personal" else "net_group_weight"]
    text += f" · 净权重 {weight:.2%} · 弃/跟/再加 {counts['fold']}/{counts['call']}/{counts['reraise']}"
    unknown = row.get(name+"_unknown_depth")
    if unknown:
        text += f" · 深度未知 {unknown}次"
    if row.get("response_basis") == "observed_actions_only":
        text += f" · {row[name+'_sources']}组来源"
    return text


def _detail(row, total, lead, selected):
    kind = "首次加注" if row.get("street")=="preflop" else "首次下注"
    if row.get("kind")=="reraise":
        kind = "再次加注"
    prior = "此前有跟注" if row.get("prior_call") else "此前无人跟注"
    size = SIZES.get(row.get("size"),"尺寸未知")
    depth = DEPTHS.get(row.get("depth"),"未知")
    pos = row.get("position") or "位置未知"
    counts = f"候选中模拟 {total}次"
    if selected is not None:
        counts += f"（首选分支 {lead}次）"
    if row["simulated_uses"] > total:
        counts += f" · 未选过牌计划 {row['simulated_uses']-total}次"
    lines = [f"{row['seat']}号位 · {pos} · {row['active']}人 · 面对{kind} · {prior}",
             f"增量{size} · 有效后手{depth} · {counts}",
             describe(row)["text"],_layer(row,"personal"),_layer(row,"group")]
    for name,label in (("personal","个人"),("group","群体")):
        rate = row.get(name+"_rate")
        if row.get("chosen_"+name) and rate:
            lines.append(f"{label}按手平均 · 弃牌 {rate['fold']:.1%} · 跟注 {rate['call']:.1%} · 再加 {rate['reraise']:.1%}")
    validation = row.get("personal_validation") or {}
    if "holdout_hands" in validation:
        note = (f"按时间验证 · 个人训练 {validation['training_hands']}手 · 群体对照 {validation['peer_hands']}手"
                f" · 留出 {validation['holdout_hands']}手")
        if validation.get("split") == "earlier_disjoint_sources":
            note += f" · 训练与留出来源分离，留出 {validation['holdout_sources']}组"
            removed = validation["excluded_training_hands"] + validation["excluded_peer_hands"]
            if removed:
                note += f" · 剔除同源 {removed}手"
        if validation.get("shared_source"):
            note += " · 训练和留出有共同来源"
        lines.append(note)
    if "personal_brier" in validation:
        lines.append(f"预测误差（越低越好） · 群体 {validation['peer_brier']:.4f} · 加入个人 {validation['personal_brier']:.4f}")
    lines.append(f"通用响应净权重 {row['prior_weight']:.2%}")
    return "\n".join(lines)


def _ranges(result):
    """Only count range modules recording actual use, never a loaded identity."""
    applied = []
    issues = []
    for seat,row in result.get("ranges",{}).items():
        if row.get("profile_status") in ("PROFILE_PARSE_ERROR", "LOOKUP_ERROR"):
            issues.append(f"{seat}号位范围画像读取或解析失败，未采用其范围调整。")
        if row.get("identity_issue"):
            issues.append(f"{seat}号位身份未核实，已停用个人画像。")
        reasons = []
        if row.get("calibrated_models"):
            reasons.append("行动倾向")
        if row.get("show_samples"):
            reasons.append("亮牌")
        if any((step.get("preflop") or {}).get("own_raise_size_modeled")
               for step in row.get("route",())):
            reasons.append("加注尺寸")
        if reasons:
            applied.append(f"{seat}号位（{'、'.join(reasons)}）")
    summary = "范围估计另计 · "+"、".join(applied) if applied else "范围估计另计，未见个人倾向、亮牌或加注尺寸调整记录。"
    return "\n".join([summary, *issues])


def build(result):
    """Prepare the per-decision view once on the existing calculation worker."""
    calibration = (result.get("baseline") or {}).get("calibration77")
    if not calibration:
        if result.get("enumeration"):
            summary = "封闭河牌 · 无后续对手响应"
            return dict(summary=summary,detail=summary+"\n"+_ranges(result))
        return None
    selected = _selected(result)
    street = STREETS.get(calibration.get("street"),"本街")
    cutoff = calibration.get("cutoff") or result.get("history_cutoff") or "未记录"
    contexts = []
    for key,row in result.get("history_responses",{}).items():
        if row.get("model")=="calibration77" and row.get("simulated_uses"):
            total,lead = _uses(row,selected)
            contexts.append((key,row,total,lead))

    def order(item):
        _,row,total,lead = item
        return (bool(total),bool(row.get("chosen_personal")),bool(row.get("chosen_group")),
                bool(lead),lead,total,row["simulated_uses"])

    contexts.sort(key=order,reverse=True)
    key = None
    if contexts:
        key,row,total,lead = contexts[0]
        branch = "首选分支" if lead else "其他候选" if selected else "模拟分支"
        if not total:
            branch = "未选过牌计划"
        layers = [_layer(row,k,compact=True) for k in ("personal","group")]
        if not row.get("chosen_group"):
            layers[-1] = "群体手数不足，采用通用响应"
        summary = f"{street}响应示例 · {branch} · {row['seat']}号位 · "+" · ".join(layers)
    else:
        reason = REASONS.get(calibration.get("fallback_reason"),"无可展示的历史响应")
        suffix = "，采用通用响应" if calibration["generic_uses"] else ""
        summary = f"{street}响应 · {reason}{suffix}"
    lines = [f"{street}对手响应 · 历史截止 {cutoff}",
             (f"模拟调用（含对照） · 个人 {calibration['personal_uses']}次 · 群体 {calibration['group_uses']}次"
              f" · 仅通用 {calibration['generic_uses']}次"),
             "同次模拟可同时使用个人和群体。历史机会按手加权，不同情境的样本可能重叠。",
             "匹配条件逐层增加 · 尺寸档、人数、此前跟注、位置、筹码深度。权重在牌力与规则校验前计算。"]
    bluff = calibration.get("bluff") or {}
    if bluff.get("reason") == "showdown_selection_bias":
        count = bluff.get("showdown_aggression_hands")
        note = f"观察到{count}手进攻亮牌，" if count is not None else ""
        lines.append("诈唬率未知。"+note+"亮牌样本有选择偏差。")
    else:
        lines.append("诈唬率未知。仅凭弃牌、跟注或加注无法判断底牌与动机。")
    lines.append("已核手数包含无匹配行动的牌局。证据强度评估响应预测，不能推断底牌、胜率或收益。")
    lines.append(_ranges(result))
    if not contexts:
        lines.append(summary)
    for _,row,total,lead in contexts:
        lines.extend(("",_detail(row,total,lead,selected)))
    return dict(summary=summary,detail="\n".join(lines),example_key=key,contexts=len(contexts))

