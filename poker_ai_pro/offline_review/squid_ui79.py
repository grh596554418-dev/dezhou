"""Read-only rendering of the neutral and sensitivity columns in baseline.squid79."""
from math import isfinite
from types import SimpleNamespace

MISSING = "鱿鱼项未知，无法比较总 EV"
LABELS = {"FOLD":"弃牌","CHECK":"过牌","CALL":"跟注到","BET":"下注","RAISE":"加到","ALL_IN":"全下到"}


def missing_text(result):
    """Use one blocked settlement explanation in the replay, panel and log."""
    audit = (result.get("baseline") or {}).get("squid86") or {}
    if (audit.get("status") == "blocked" and isinstance(audit.get("detail"), str)
            and (audit.get("not_dealt") or audit.get("reason") in
                 ("remaining_conflict", "conflicting_evidence", "recovery_unverified", "dynamic_unconfirmed"))):
        return MISSING+"\n"+audit["detail"]
    return MISSING


def _seats(values):
    return "/".join(map(str, values)) or "无"


def _money(value):
    return f"{value:+.1f}" if abs(value)>=.05 else "0.0"


def _action(row):
    if row["plan"]=="CHECK_FREE":
        return "过牌后不再投入"
    label = LABELS[row["action"]]
    return label if row["action"] in ("CHECK","FOLD") else f"{label} {row['target']}"


def _valid(audit, actions, snapshot, baseline):
    holders,others = audit["holders"],audit["nonholders"]
    hero = audit["hero"]
    dynamic = audit.get("dynamic165")
    if dynamic is not None:
        part = baseline["squid86"]
        if (dynamic != baseline["settlement95"]["dynamic165"] or
                any(part[k]!=v for k,v in dynamic.items()) or dynamic["holders"]!=holders
                or dynamic["dealt"]!=sorted(holders+others) or hero not in dynamic["dealt"]
                or dynamic["remaining"]!=audit["remaining"] or dynamic["count"]!=len(holders+others)+dynamic["away"]
                or audit["remaining"]!=len(others)+dynamic["away_missing"]-1
                or audit["payer_cost"]!=(dynamic["count"]-1)*6*audit["bb"]):
            return False
        if snapshot:
            from ..dynamic_ev165 import facts
            if facts(snapshot)!=dynamic or snapshot["replay"]["hero_seat"]!=hero:
                return False
    elif sorted(holders+others)!=list(range(1,10)) or audit["remaining"]!=8-len(holders):
        return False
    if (hero not in range(1,10) or audit["remaining"]<=0
            or audit["hero_holds"] is not (hero in holders)
            or audit["speeds"]!=[1.,.5,2.] or audit["included_in_total"] is not True
            or len(actions)!=len(audit["rows"]) or audit["reference"]["action"] not in ("FOLD","CHECK")):
        return False
    if snapshot and dynamic is None:
        replay,state = snapshot["replay"],snapshot["state"]
        expected = ["present" if s in holders else "absent" for s in range(1,10)]
        owners = list(state["squid_owners"])
        part = baseline.get("squid86") or {}
        if "squid_proof101" in replay or "recovery101" in part:
            from ..squid_proof101 import validate
            dealt = replay["legal_rule_profile"]["clockwise_dealt_seats"]
            proof = validate(SimpleNamespace(**state), replay, dealt)
            if (not proof or proof != part.get("recovery101")
                    or proof != baseline["settlement95"].get("recovery101")):
                return False
            owners = proof["owners"]
        if (replay["game"]!="classic-squid" or replay["hero_seat"]!=hero
                or state["squid_remaining"]!=audit["remaining"]
                or owners!=expected or replay["blinds"][1]!=audit["bb"]):
            return False
    for row,info in zip(actions,audit["rows"]):
        if ((info["action"],info["target"])!=(row["action"],row["target"])
                or not abs(info["delta"][0]-row["squid_ev"])<1e-6
                or not abs(row["chip_ev"]+row["squid_ev"]-row["total_ev"])<1e-6):
            return False
    return True


def _display(audit, info):
    """Translate physical seats only for a desktop view. Leave every proof unchanged."""
    dynamic = audit.get("dynamic165")
    if not dynamic or not dynamic["desktop"]:
        return audit, info, ""
    from ..seat_rules import CLOCKWISE_SEATS
    numbers = {seat: n for n,seat in enumerate(CLOCKWISE_SEATS,1)}
    view = dict(audit, hero=numbers[audit["hero"]],
                holders=sorted(numbers[s] for s in audit["holders"]),
                nonholders=sorted(numbers[s] for s in audit["nonholders"]))
    display_info = dict(info, award=[info["award"][s-1] for s in CLOCKWISE_SEATS])
    return view, display_info, f" · 离座持鱼 {dynamic['away']-dynamic['away_missing']} 人"


def _detail(audit,lead,info,base,away=""):
    hero,bb = audit["hero"],audit["bb"]
    held = audit["hero_holds"]
    ref = audit["reference"]
    sample = (f"河牌按范围枚举 {audit['enumerated_combos']} 种底牌"
              if audit["method"]=="conditional_enumeration" else f"抽样 {audit['samples']} 次")
    award = " · ".join(f"{s}号 {info['award'][s-1]:.1%}" for s in audit["nonholders"])
    lines = [
        f"鱿鱼剩 {audit['remaining']} 条 · 本方 {hero}号 · 已持座位 {_seats(audit['holders'])} · 未持座位 {_seats(audit['nonholders'])}{away}",
        f"首选{_action(info)} · {sample} · 仅主池唯一赢家可获鱼，边池不发。",
        f"本手新获鱼概率 · {award}",
        f"本手不发鱼 · 主池平分 {info['split']:.1%} · 已持者独赢 {info['holder_win']:.1%}",
        "",
        f"轮末唯一无鱼者共付 {audit['payer_cost']}（{audit['payer_cost']/bb:g} BB），每名持有者收 {audit['payment_per_winner']}（6 BB）。两种净结果相差 {audit['payer_swing']}。",
        "固定本手中性响应，假设未持者未来等速获鱼，仅改变本方相对速度。付款概率指本方最终付款的概率。",
        f"比较基准为{base}。净转移含轮末收付，鱿鱼 EV 只计相对基准的增量。"]
    if held:
        lines.append("本方已持鱼，轮末收款固定，所有动作的鱿鱼增量均为零。")
    for j,label in enumerate(("等速","半速","双速")):
        lines.append(f"{label} · 付款 {info['payer'][j]:.1%}（基准 {ref['payer'][j]:.1%}）"
                     f" · 净转移 {_money(info['transfer'][j])} · 鱿鱼 EV {_money(info['delta'][j])}"
                     f" · 可抵消 {info['break_even_extra'][j]:.1f}")
    lines.extend((
        "可抵消额仅指相对基准可承受的牌池 EV 损失，不能作为加注额度或再加到总 EV。",
        f"首选中性估算 · 牌池 EV {_money(lead['chip_ev'])} · 鱿鱼 EV {_money(lead['squid_ev'])} · 合计 {_money(lead['total_ev'])}（已含鱿鱼）",
        "按中性 EV 比较，计入鱿鱼后最高项"+("改变。" if audit["lead_changed"] else "有重合。")))
    return "\n".join(lines)


def _proof86(snapshot, baseline):
    lines = []
    extra = baseline.get("squid86") or {}
    if extra.get("detail"):
        lines.append(extra["detail"])
    if not snapshot:
        return lines
    replay, state = snapshot["replay"], snapshot["state"]
    if "dynamic164" in replay:
        if replay["dynamic164"].get("hero_recovered"):
            lines.append("鱼标补证 · 本方受控件遮挡，已按动态轮账本核对。")
        return lines
    proof = replay.get("squid_evidence86") or {}
    if (not proof.get("recoveries") or proof.get("hand") != state.get("hand_id")
            or proof.get("frame") != state.get("evidence")
            or proof.get("remaining") != state.get("squid_remaining")
            or tuple(proof.get("owners") or ()) != tuple(state.get("squid_owners") or ())):
        return lines
    reasons = {"one_obscured_conservation": "九人参轮，仅一席被挡，按剩余数和其余八席核对",
               "same_hand_hero_badge": "本手此前直接读到本方鱼标，当前另八席与剩余数吻合",
               "same_hand_direct": "本手此前画面已直接读到，房号、九席昵称和剩余数均一致",
               "adjacent_hand_no_rollover": "相邻手未换轮，房号、九席昵称和剩余数均一致"}
    for entry in proof["recoveries"]:
        seat = entry["seat"]
        if (type(seat) is not int or not 1 <= seat <= 9 or entry.get("reason") not in reasons
                or entry.get("value") != state["squid_owners"][seat-1]):
            continue
        value = "持鱼" if entry["value"] == "present" else "未持鱼"
        lines.append(f"鱼标补证 · {seat}号{value} · {reasons[entry['reason']]} · 证据帧 {entry['source_frame']}")
    return lines


def build(result,lead,snapshot=None):
    """Use the displayed strategy leader, which may differ from the neutral maximizer."""
    baseline = result.get("baseline") or {}
    if "squid79" not in baseline:
        if not (baseline and snapshot and snapshot["replay"].get("game")=="classic-squid"):
            return None
        return dict(valid=False,summary=MISSING,detail=MISSING)
    try:
        audit = baseline["squid79"]
        actions = result["actions"]
        if not _valid(audit,actions,snapshot,baseline):
            raise ValueError
        index = actions.index(lead)
        info = audit["rows"][index]
        ref = audit["reference"]
        if (not all(len(x)==3 and all(map(isfinite,x)) for x in (
                info["delta"],info["transfer"],info["break_even_extra"],info["payer"],ref["payer"]))
                or len(info["award"])!=9 or not all(-1e-9<=p<=1+1e-9 for p in (
                    info["hero_award"],info["split"],info["holder_win"],*info["award"],*info["payer"],*ref["payer"]))):
            raise ValueError
        base = "常规过牌" if ref["action"]=="CHECK" else "弃牌"
        own = "本方已持" if audit["hero_holds"] else f"本手获鱼 {info['hero_award']:.1%}"
        view, display_info, away = _display(audit,info)
        summary = (f"鱿鱼剩{audit['remaining']} · 已持 {_seats(view['holders'])}{away} · {own}"
                   f" · 等速假设最终付款 {info['payer'][0]:.1%} · 较{base} {_money(info['delta'][0])}（已计入）")
        detail = _detail(view,lead,display_info,base,away)
        if (audit.get("dynamic165") or {}).get("away_missing"):
            summary += " · 假设未持鱼离座者不返回"
            detail += "\n若离座无鱼玩家不返回，其为最终付款人。本方不再承担付款风险。"
        if "bounds108" in audit:
            from ..g54.poker_math.squid_round import SquidRound
            from ..squid108 import bounds
            state = SquidRound(frozenset(audit["holders"]),audit["bb"])
            check = bounds(state,audit["hero"],actions,ref,audit["rows"])
            if check != audit["bounds108"]:
                raise ValueError
            if not audit["hero_holds"]:
                item = check["rows"][index]
                low,high = item["total_range"]
                detail += (f"\n固定本手结果分布，允许各座未来获鱼速度不同且保持不变。"
                           f"首选总 EV 范围 {_money(low)} 至 {_money(high)}，"
                           f"与同一组速度下的最佳候选相比最多落后 {item['max_regret']:.1f} 筹码。"
                           "范围包含极端假设，未用于调整建议。")
        proof = _proof86(snapshot, baseline)
        if proof:
            detail = "\n".join([*proof, detail])
            if any(line.startswith("鱼标补证") for line in proof):
                summary += " · 鱼标已补证"
        return dict(valid=True,summary=summary,detail=detail,lead_index=index)
    except (KeyError,TypeError,IndexError,ValueError,ArithmeticError):
        return dict(valid=False,summary=MISSING,detail=MISSING)

