"""Select a follow-up from observed decisions; render factual offline summaries."""
from . import quality125
from .console121 import REASONS, MOVES, STREETS

TOPICS = {
    "counter126": ("postflop","备选动作复核"),
    "jam127": ("jam_odds","全押及跟注"),
    "ranges128": ("range_power","对手范围"),
    "entry129": ("preflop","翻前入池"),
    "river130": ("river","河牌决策"),
    "squid131": ("squid_odds","鱿鱼归属和收益"),
}
MODES = {"normal":"普通局","squid":"经典鱿鱼","dynamic":"动态经典鱿鱼","mixed":"普通局、经典鱿鱼与动态经典鱿鱼"}
DYNAMIC = {"mixed":"混合","short":"短桌","join":"新玩家加入","replace":"换人","return":"离座返回",
           "away":"玩家离座","stall":"停滞","high":"高赔付","tail":"尾轮","full":"满桌"}
REASON = dict(REASONS,no_review="没有适用的专项证据",training_not_robust="搜索组间优势不稳健",
              familywise_floor="多组校正后区间下限不足",no_exposure="候选未改变实际决策",
              screen_incomplete="筛查轮次截断",unchanged_baseline="未选出优于基准的候选",negative_group="存在负均值对手组")


def prioritize(report,audit):
    """Provisional workload, never an EV correction. Count each spot once per topic."""
    flagged = {f["digest"]:f["reasons"] for f in audit["flags"]}
    scores = dict.fromkeys(TOPICS,0)
    for spot in quality125.spots(report):
        row = spot["row"]
        reasons = flagged.get(row["input_sha256"],[])
        weight = 1+len(reasons)+3*("neutral_loss_supported" in reasons)
        street = spot["street"]
        if street=="preflop":
            scores["entry129"] += weight
        else:
            scores["counter126"] += weight
        if street=="river":
            scores["river130"] += 3*weight
        if (spot["actual"][0]=="ALL_IN" or
                any(e["kind"]=="ALL_IN" and e["street"]==street for e in spot["history"])):
            scores["jam127"] += 3*weight
        if row["due"] and ("scenario_split" in reasons or row["pot_odds"]>=.25):
            scores["ranges128"] += 2*weight
        if spot["holders"] is not None and spot["seat"] not in spot["holders"]:
            values = [a["squid_ev"] for a in row["actions"]]
            scores["squid131"] += weight*(2 if max(values)-min(values)>spot["bb"] else 1)
    order = sorted(TOPICS,key=lambda k:-scores[k])
    return dict(order=order,scores=scores,decisions=audit["decisions"],flagged=len(audit["flags"]))


def evidence(name,review,report):
    """Rank supporting comparisons, never use realized chips to choose the topic."""
    games = {(u["seed"],g["hand"]):g for u in report["units"] for g in u["games"]}
    draws = review["evidence"].get("draws",1)
    examples = []
    for case in review["cases"]:
        actual = tuple(case["actual"])
        data = dict(seed=case["seed"],hand=case["hand"],position=case["position"],
                    street=case["street"],actual=list(actual),draws=draws)
        game = games[case["seed"],case["hand"]]
        data.update(chips=game["chips"],bb=report["bb"])
        if name=="ranges128":
            base = case["predictions"][0]
            alt = min(case["predictions"][1:],key=lambda x:x["brier"])
            data.update(ess=alt["ess"],brier_gap=base["brier"]-alt["brier"])
            signal = min(1.,abs(data["brier_gap"]))
        else:
            if name=="jam127":
                row = next(x for x in case["scenarios"] if x["odds"]==1.)
                ess = row["ess"]
                if tuple(row["move"])==actual:
                    row = row["comparison"]
            else:
                alternatives = [r for r in case["rows"] if tuple(r["move"])!=actual]
                if not alternatives:
                    continue
                row = max(alternatives,key=lambda x:x["delta_bb"])
                ess = case["ess"]
            delta,se = row["delta_bb"],row["paired_se_bb"]
            data.update(ess=ess,alternative=row["move"],delta=delta,se=se,
                        chip_delta=row["chip_delta_bb"],squid_delta=row["squid_delta_bb"])
            signal = max(0.,delta-(se or 0.))/(1+abs(delta))
        # Bound both the uncertainty discount and the EV signal. A large
        # low-support swing should not dominate a well-sampled comparison.
        data["support"] = min(1.,data["ess"]/max(1,draws))*(.5+signal)
        examples.append(data)
    relevant = [x for x in examples if (name!="river130" or x["street"]=="river") and
                (name!="counter126" or x["street"]!="preflop")]
    key = lambda x:x["support"]
    return dict(status=review["status"],cases=len(examples),failed=len(review.get("failed",[])),
                support=sum(map(key,relevant)),example=max(relevant or examples,key=key,default=None))


def focus(plan,reviews):
    high = max(plan["scores"].values(),default=0) or 1
    priorities = {}
    for name in plan["order"]:
        review = reviews[name]
        support = review.get("support",review["cases"])
        if plan["scores"][name] and support>0:
            priorities[name] = plan["scores"][name]/high + support/(1+support)
    selected = max(priorities,key=priorities.get,default=None)
    return TOPICS[selected][0] if selected else None


def _move(item):
    kind,target = item
    label = MOVES.get(kind,kind)
    if kind not in ("FOLD","CHECK"):
        label += f"至本街累计 {target} 筹码"
    return label


def example_text(row):
    examples = [v["example"] for v in row.get("reviews",{}).values()
                if v.get("example") and "delta" in v["example"]]
    if not examples:
        return None
    x = max(examples,key=lambda item:item["support"])
    gap = x["delta"]
    direction = f"高 {gap:.2f}" if gap>=.005 else f"低 {-gap:.2f}" if gap<=-.005 else "相差不足 0.01"
    result = (f"案例取自种子 {x['seed']} 的第 {x['hand']+1} 手，位置 {x['position']}，"
              f"{STREETS[x['street']]}实际选择{_move(x['actual'])}。"
              f"相同隐藏牌下，模型估计改为{_move(x['alternative'])}的期望收益比原动作{direction} 个大盲。"
              f"{x['draws']} 次模拟按权重折算约 {x['ess']:.1f} 个有效样本。")
    if x["se"] is not None:
        result += f"配对差值的近似标准误为 {x['se']:.2f} 个大盲。"
    if x["squid_delta"]:
        result += f"其中鱿鱼预期收益差为 {x['squid_delta']:+.2f} 个大盲。"
    result += (f"这手实际筹码净变化为 {x['chips']:+d}，不含轮末鱿鱼支付。"
               "单手输赢不能验证模型预测，筛选出的差异还需独立复测。")
    return result


def _number(x):
    return "暂无" if x is None else f"{x:.3f}"


def summary(state):
    title = ("普通局与经典鱿鱼" if state["mode"]=="mixed" and "dynamic" not in state["tracks"]
             else MODES[state["mode"]])
    detail = [f"# 离线训练 · {title}",
              f"运行状态为{state['status']}，累计完成 {state['cycles']} 个训练周期。",
              f"单次预算 {state['seconds']:g} 秒，本次已用 {state['elapsed']:.1f} 秒。"
              "到时停止派发任务，保留已结算手牌。",
              "正式引擎使用自适应采样。" if state["samples"] is None else
              f"固定采样 {state['samples']} 次仅供核对流程，不能晋级。"]
    if state.get("resources"):
        detail.append(state["resources"]["text"])
    if state.get("failed_cycles"):
        detail.append(f"另有 {state['failed_cycles']} 个异常周期已隔离，不计入成功或收益。")
    for mode,row in state["tracks"].items():
        detail.append(f"## {MODES[mode]}")
        counts = row.get("hand_counts",[0,0,0])
        if mode=="dynamic":
            detail.append(f"动态训练计划 {state['dynamic_rounds']} 轮，另加 {(state['dynamic_rounds']+3)//4} 轮独立留出。"
                          f"使用正式模拟引擎，情景为{DYNAMIC[state['scenario']]}。")
            for key,label,hands in (("train","训练",counts[1]),("holdout","独立留出",counts[2])):
                stream = row.get(key)
                if not stream:
                    detail.append(f"{label}已保存 {hands} 手，待完成后汇总。")
                    continue
                detail.append(f"{label}种子 {stream['seed']} 至 {stream['stop_seed']-1}，"
                              f"已保存 {hands} 手，引擎决策 {stream['engine_actions']} 次，结算 {stream['settled']} 轮，"
                              f"停滞 {stream['stalled']} 轮，达到手数上限 {stream['limit']} 轮。")
                detail.append(f"{label}情景覆盖"+"、".join(
                    f"{DYNAMIC[key]} {item['rounds']} 轮" for key,item in stream["modes"].items())+"。")
                if stream["settled"]:
                    detail.append(f"{label}完整轮本方净筹码 {stream['hero_chips']}，"
                                  f"鱿鱼转账 {stream['hero_squid']}，合计 {stream['combined']} 筹码。")
            detail.append("未结算轮单列，未计入收益。上述动态模拟样本不足以证明策略改善，不据此晋级。")
            continue
        phase = ("本轮已完成" if "evaluate" in row else "独立留出中" if "search" in row or counts[2] else
                 "搜索中" if counts[1] else "专项复核中" if "screen" in row else
                 "初筛中" if counts[0] else "尚未开始")
        detail.append(f"{phase}。本周期已结算 {sum(counts)} 手模拟，"
                      f"其中初筛 {counts[0]} 手、搜索 {counts[1]} 手、独立留出 {counts[2]} 手。"
                      "同牌不同候选各计一手。")
        if "screen" in row:
            item = row["screen"]
            detail.append(f"筛查 {item['hands']} 手，共 {item['decisions']} 次决策，"
                          f"标记 {item['flagged']} 次，截断 {item['incomplete']} 轮。")
            detail.append("筛查起手位置覆盖 "+"、".join(item["positions"])+"。")
            top = [TOPICS[k][1] for k in item["order"] if item["scores"][k]]
            detail.append("优先复核"+"、".join(top[:2])+"。" if top else "暂无可定位的疑难动作。")
        reviews = row.get("reviews",{})
        if reviews:
            completed = [f"{TOPICS[k][1]} {v['cases']} 例" for k,v in reviews.items() if v["cases"]]
            if completed:
                detail.append("已复核"+"，".join(completed)+"。")
            missing = [TOPICS[k][1] for k,v in reviews.items() if not v["cases"]]
            if missing:
                detail.append("、".join(missing)+"无有效样本，未作判断。")
            text = example_text(row)
            if text:
                detail.append(text)
            failed = sum(x["failed"] for x in reviews.values())
            if failed:
                detail.append(f"另有 {failed} 个样本复核失败，不计入有效证据。")
        if "profile" in row:
            p = row["profile"]
            if p["status"]=="not_provided":
                detail.append("未接入历史库，只使用模拟对手。")
            else:
                info = p["summary"]
                detail.append(f"历史库共 {info.get('database_hands',0)} 手，"
                              f"同玩法 {info.get('game_hands',0)} 手，"
                              f"有效 {info.get('usable_hands',0)} 手，"
                              f"可用响应 {info.get('opportunities',0)} 次。")
                if "profile253" not in row:
                    detail.append("仅把匿名历史频率用于模拟压力测试，不进入独立留出。" if p["status"]=="shrunk" else
                                  "历史支持不足，保留模拟对手。")
        profile = row.get("profile253")
        if profile and profile["status"]!="not_provided":
            info = profile["summary"]
            train,held = info["train"],info["holdout"]
            detail.append(f"对手画像按记录可用时间和独立来源切分，含无人加注的牌局。"
                          f"训练 {train['hands']} 手、{train['sources']} 个来源，"
                          f"留出 {held['hands']} 手、{held['sources']} 个来源。"
                          "仅训练段匿名统计可用于模拟，留出段只做预测核验。")
            if mode=="squid":
                detail.append(f"有行动前持鱼证据的训练牌局 {info['known_fish_hands']} 手，未知不计为无鱼。")
            for key,title in (("vpip","VPIP"),("pfr","PFR"),("three_bet","3Bet"),
                              ("vs_raise","面对下注或加注"),("cbet","翻牌持续下注"),
                              ("size","下注尺度"),("all_in","全下"),("call_all_in","跟全下")):
                m = profile["metrics"][key]
                s = m["scores"]
                result = (f"布里尔分数 {s['candidate_brier']:.3f}，群体基准 {s['group_brier']:.3f}，越低越好。"
                          if s else "缺少训练或留出证据。")
                detail.append(f"{title} 训练 {m['train']['n']} 次，留出核验 {m['scored']} 次。{result}")
        if "replay" in row and row["replay"]["status"]!="not_provided":
            m = row["replay"].get("metrics") or {}
            detail.append("历史支持达到离线检查要求。" if row["replay"]["enough"] else
                          "历史外推证据不足，不能据此认定历史模型更优。")
            detail.append(f"历史留出 {m.get('holdout_hands',0)} 手，"
                          f"Brier 分数从 {_number(m.get('baseline_brier'))} 到 {_number(m.get('candidate_brier'))}，"
                          "该分数越低越好。")
        if row.get("focus"):
            label = next(name for key,name in TOPICS.values() if key==row["focus"])
            detail.append(f"联合搜索重点为{label}。")
        elif "focus" in row:
            detail.append("没有足够证据确定重点，沿用预设对照进行流程核查，不纳入晋级。")
        if "search" in row:
            x = row["search"]
            detail.append(f"搜索完成 {x['hands']} 手，截断 {x['incomplete']}，冻结候选 {x['candidate']}。")
        if "evaluate" in row:
            x = row["evaluate"]
            unit = "轮" if mode=="squid" else "手"
            interval = x["ci95"]
            bounds = f"[{interval[0]:.3f}, {interval[1]:.3f}]" if interval else "样本不足"
            detail.append(f"独立留出完成 {x['hands']} 手模拟，截断 {x['incomplete']}，"
                          f"获得 {x['complete_pairs']} 对有效结果。")
            if x["mean_bb"] is not None:
                detail.append(f"每{unit}配对均差 {_number(x['mean_bb'])} BB，近似 95% 区间 {bounds}。")
            if x.get("group_lower_bounds") and all(v is not None for v in x["group_lower_bounds"]):
                detail.append("各组校正后下界为 "+"、".join(map(_number,x["group_lower_bounds"]))+" BB。")
            decision = "达到本次离线门槛" if x["accepted"] else "未通过，"+"、".join(
                REASON.get(k,k) for k in x["reasons"])
            detail.append(decision+"。")
    detail.append("本报告只反映模拟和可复核的历史样本。未写入业务库，未自动更改面板参数。")
    if not state["complete"]:
        detail.append(f"最后进度为“{state['stage']}”。继续使用相同配置启动，将从现有断点恢复。")
    return "\n\n".join(detail)+"\n"
