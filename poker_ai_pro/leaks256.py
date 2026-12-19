"""Offline strategy screening. Results and later cards are deliberately absent."""
from collections import Counter
from math import isclose, isfinite

from . import base73, engine121, hand112, review255, scenarios254


MIN_HANDS = 3
MIN_DRAWS = 30
TITLES = dict(
    pre_loose="翻前入池偏松",pre_tight="翻前入池偏紧",
    excess_3bet="3Bet 偏多",missed_3bet="错过 3Bet",
    blind_fold="盲位防守不足",blind_loose="盲位防守偏宽",
    fold="过度弃牌",call="过度跟注",jam="过度主动全下",
    value="错失价值下注",bluff="空气牌诈唬过多",missed_bluff="错过诈唬机会",
    size="下注尺度偏差",multi="多人池高估",deep="深码投入风险",
    catch="河牌抓诈偏差",fish="鱿鱼估值取舍",held="持鱼后策略偏差",
    tail="尾轮策略偏差")


def priority(record):
    """Exposure-based queueing only. A large pot or a jam is not evidence of error."""
    if record.get("review") or record.get("error") or record.get("missing"):
        return 0.
    try:
        v = record["view"]
        move,target = hand112._decision(v,record["move"])
        extra = max(0,target-v.committed[v.seat-1])
        active = max(v.stacks[s-1]+v.committed[s-1] for s in v.active if s!=v.seat)
        exposure = min(extra,max(active-v.committed[v.seat-1],0))
        return 1.+(v.pot+v.due+exposure)/v.bb
    except (KeyError,TypeError,ValueError,AttributeError,IndexError,ArithmeticError):
        return 0.


def _fish(record):
    v = record["view"]
    if record.get("dynamic") is not None:
        state,slots = record["dynamic"]
        return slots[v.seat] in state.holders,state.remaining,len(state.players)
    owners = record.get("holders")
    if owners is None:
        return False,None,0
    return v.seat in owners,8-len(owners),9


def _rules(record,identity):
    """Reserve confirmed findings for exact contradictions, never estimated EV rankings."""
    v,note = record["view"],record.get("note") or {}
    held,left,count = _fish(record)
    if note.get("input_sha256",identity)!=identity:
        return "原决策输入与重建前缀不符"
    if note.get("input_snapshot") and base73.digest(note["input_snapshot"])!=identity:
        return "原决策输入摘要不符"
    for option in note.get("actions") or note.get("options") or ():
        if any(option.get(k) is None for k in ("action","target","chip_ev","squid_ev","total_ev")):
            raise KeyError("incomplete candidate")
        kind,target = option["action"],option["target"]
        # Engine EV records keep the existing street contribution on folds.
        if kind=="FOLD" and target==v.committed[v.seat-1]:
            target = 0
        try:
            hand112._decision(v,(kind,target))
        except ValueError:
            return "候选动作或街道目标额不合法"
        chips,fish,total = (option[k] for k in ("chip_ev","squid_ev","total_ev"))
        if not all(map(isfinite,(chips,fish,total))) or not isclose(chips+fish,total,abs_tol=1e-6):
            return "候选总 EV 与筹码及鱿鱼 EV 之和不符"
        if (left is None or held) and abs(fish)>1e-6:
            return "普通桌或已经持鱼时存在非零鱿鱼收益差"
        if abs(fish)>6*v.bb*count+1e-6:
            return "鱿鱼 EV 差超出本轮支付范围"
    return None


def _codes(record,other=None):
    """With no alternative, enumerate opportunities. Otherwise test a supported contrast."""
    v = record["view"]
    held,left,_ = _fish(record)
    actual = record["move"]
    opportunity = other is None
    if opportunity:
        other = actual
    a,b = actual[0],other[0]
    raise_a,raise_b = actual[1]>v.high,other[1]>v.high
    call_a = a in ("CALL","ALL_IN") and not raise_a
    call_b = b in ("CALL","ALL_IN") and not raise_b
    paid = v.due>0
    can_raise = v.minimum is not None
    if paid:
        if opportunity or a=="FOLD" and b!="FOLD":
            yield "fold"
        if opportunity or call_a and b=="FOLD":
            yield "call"
        if v.street=="preflop":
            if opportunity or a!="FOLD" and b=="FOLD":
                yield "pre_loose"
            if opportunity or a=="FOLD" and b!="FOLD":
                yield "pre_tight"
            if v.raises==1 and can_raise:
                if opportunity or raise_a and not raise_b:
                    yield "excess_3bet"
                if opportunity or not raise_a and raise_b:
                    yield "missed_3bet"
            if v.position in ("BB","SB") and v.raises:
                if opportunity or a=="FOLD" and b!="FOLD":
                    yield "blind_fold"
                if opportunity or a!="FOLD" and b=="FOLD":
                    yield "blind_loose"
    if can_raise and (opportunity or a=="ALL_IN" and raise_a and b!="ALL_IN"):
        yield "jam"
    if raise_a and can_raise and (opportunity or raise_b and actual[1]!=other[1]):
        yield "size"
    if v.board:
        strength = scenarios254._strength(v.hand,v.board)
        if can_raise and strength=="strong" and (opportunity or not raise_a and raise_b):
            yield "value"
        if can_raise and strength=="air":
            if opportunity or raise_a and not raise_b:
                yield "bluff"
            if opportunity or not raise_a and raise_b:
                yield "missed_bluff"
        if v.street=="river" and paid and strength=="medium" and (
                opportunity or call_a and b=="FOLD" or a=="FOLD" and call_b):
            yield "catch"
    over = (call_a or raise_a) and b in ("CHECK","FOLD")
    # Before the flop, pending seats and forced blinds alone do not establish
    # a multiway pot. Count only still-active opponents with voluntary chips.
    opponents = set(v.active)-{v.seat}
    if v.street=="preflop":
        opponents &= {e.seat for e in v.history if e.paid>0}
    if len(opponents)>=2 and (paid or can_raise) and (opportunity or over):
        yield "multi"
    effective = min(v.stack,max(v.stacks[s-1]+v.committed[s-1] for s in v.active
                                if s!=v.seat)-v.committed[v.seat-1])
    if effective>100*v.bb and (opportunity or actual[1]>other[1] and (call_a or raise_a)):
        yield "deep"
    if left is not None:
        yield "held" if held else "fish"
        if left<=2:
            yield "tail"


def _contrasts(record,identity):
    raw = record.get("review")
    if not raw:
        return None
    if raw["input_sha256"]!=identity or tuple(raw["move"])!=tuple(record["move"]):
        raise ValueError("复核对象不匹配")
    summary = review255.summarize(raw)
    if raw["initial_samples"]<MIN_DRAWS:
        return None
    v = record["view"]
    best = {}
    for j,pair in enumerate(summary["versus_actual"],1):
        move = hand112._decision(v,(pair["action"],pair["target"]))
        if pair["conclusion"]!="higher":
            continue
        low = min(pair[k]["interval"][0] for k in ("initial","final"))/v.bb
        if low<=0:
            continue
        a,b = raw["actions"][0],raw["actions"][j]
        diff = (b["squid_ev"]-a["squid_ev"])/v.bb
        chip = (b["chip_ev"]-a["chip_ev"])/v.bb
        for code in _codes(record,move):
            # Only a chip-vs-fish tradeoff is evidence for the valuation screen.
            if code=="fish" and chip*diff>=0:
                continue
            if code not in best or low>best[code]["lower_bb"]:
                best[code] = dict(alternative=list(move),lower_bb=low,loss_bb=pair["final"]["delta"]/v.bb,
                                  chip_delta_bb=chip,squid_delta_bb=diff,samples=raw["samples"],
                                  initial_ci_bb=[x/v.bb for x in pair["initial"]["interval"]],
                                  final_ci_bb=[x/v.bb for x in pair["final"]["interval"]])
    return best


def _issue(code,bucket):
    examples = sorted(bucket["examples"],key=lambda x:-x["lower_bb"])
    n = bucket["opportunities"]
    reviewed = bucket["reviewed"]
    hits = len(examples)
    units = len({x["unit"] for x in examples})
    rate = hits/reviewed if reviewed else None
    confidence = units/(units+MIN_HANDS)
    lower = sum(x["lower_bb"] for x in examples)/hits if hits else 0.
    loss = sum(x["loss_bb"] for x in examples)/hits if hits else None
    grade = "suspected" if units>=MIN_HANDS else "insufficient"
    reason = ("两次配对复核方向一致，达到独立牌局门槛" if units>=MIN_HANDS else
              "显著样本不足三手" if hits else "复核未发现稳定偏差" if reviewed else
              "没有达到复核门槛的样本" if n else "未遇到对应机会")
    return dict(code=code,title=TITLES[code],grade=grade,reason=reason,opportunities=n,
                reviewed=reviewed,hits=hits,units=units,rate=rate,loss_bb=loss,
                confidence=confidence,score=lower*(rate or 0)*confidence,examples=examples,
                actions=dict(bucket["actions"]))


def analyze(records):
    buckets = {k:dict(opportunities=0,reviewed=0,examples=[],actions=Counter()) for k in TITLES}
    problems,missing,decisions = [],[],{}
    duplicates = reviewed = total = 0
    for r in records:
        total += 1
        ref = str(r.get("ref",total))
        unit = str(r.get("unit",ref))
        meta = dict(ref=ref,unit=unit)
        if r.get("error") or r.get("missing"):
            (problems if r.get("error") else missing).append(dict(meta,reason=str(r.get("error") or r["missing"])))
            continue
        try:
            v = r["view"]
            raw = engine121.snapshot(v,r.get("holders"),dynamic=r.get("dynamic"))["input_snapshot"]
            identity = base73.digest(raw)
            meta.update(input_sha256=identity,seq=len(v.history)+1,street=v.street,
                        seat=v.seat,position=v.position,move=list(r["move"]))
            try:
                hand112._decision(v,r["move"])
            except ValueError:
                problems.append(dict(meta,reason="实际动作或金额不合法"))
                continue
            reason = _rules(r,identity)
            if reason:
                problems.append(dict(meta,reason=reason))
                continue
            if identity in decisions:
                duplicates += 1
                if decisions[identity][0].get("review") or not r.get("review"):
                    continue
            decisions[identity] = r,meta
        except (AttributeError,KeyError,ValueError,IndexError,ArithmeticError,TypeError) as exc:
            missing.append(dict(meta,reason=f"决策证据不完整 {exc}"))
    for identity,(r,meta) in decisions.items():
        try:
            evidence = _contrasts(r,identity)
        except (AttributeError,KeyError,ValueError,IndexError,ArithmeticError,TypeError) as exc:
            missing.append(dict(meta,reason=f"复核证据无效 {exc}"))
            evidence = None
        reviewed += int(evidence is not None)
        for code in _codes(r):
            bucket = buckets[code]
            bucket["opportunities"] += 1
            bucket["actions"][r["move"][0]] += 1
            if evidence is not None:
                bucket["reviewed"] += 1
                if code in evidence:
                    bucket["examples"].append(dict(meta,**evidence[code]))
    issues = [_issue(k,b) for k,b in buckets.items()]
    issues.sort(key=lambda x:(x["grade"]!="suspected",-x["score"],x["code"]))
    for code,title,grade,entries in (("missing","证据缺失或无法核验","insufficient",missing),
                                     ("rules","计算或规则错误","confirmed",problems)):
        if entries:
            issues.insert(0,dict(code=code,title=title,grade=grade,reason=entries[0]["reason"],
                          opportunities=total,reviewed=total,hits=len(entries),rate=len(entries)/total,
                          units=len({x["unit"] for x in entries}),loss_bb=None,actions={},
                          confidence=float(grade=="confirmed"),score=0.,examples=entries))
    return dict(schema=256,records=total,duplicates=duplicates,decisions=len(decisions),reviewed=reviewed,
                confirmed=len(problems),missing=len(missing),issues=issues,
                thresholds=dict(min_hands=MIN_HANDS,min_initial_samples=MIN_DRAWS,
                                interval="paired normal 95% Bonferroni all pairs two looks",
                                priority="mean minimum lower BB * hits/reviewed * units/(units+3)"),
                auto_deploy=False,include_in_profit=False)


def render(report):
    names = dict(confirmed="确定的计算或规则错误",suspected="疑似策略偏差",insufficient="证据不足")
    lines = [f"有效决策 {report['decisions']} 次，达到复核门槛 {report['reviewed']} 次，重复 {report['duplicates']} 次。",
             "每组至少 30 次初始配对抽样，加倍后仍须同向显著。两次观察及全部配对共用 95% 正态近似区间校正。",
             "至少 3 手独立命中才列疑似。优先分按平均保守损失下界 × 复核命中率 × 命中手数占（命中手数加 3）的比例计算。",
             "复核优先选高风险决策。命中率仅描述已复核样本，多个类别可能重叠，模拟 EV 差不可相加或当作实际输赢。"]
    for grade,name in names.items():
        lines.append("### "+name)
        items = [x for x in report["issues"] if x["grade"]==grade]
        if not items:
            lines.append("暂无。")
        for x in items:
            if x["code"] in ("rules","missing"):
                lines.append(f"- {x['title']} {x['hits']} 条")
            else:
                text = f"- {x['title']}，机会 {x['opportunities']} 次，复核 {x['reviewed']} 次，命中 {x['hits']} 次，涉及 {x['units']} 手。"
                if x["hits"]:
                    text += f"命中率 {x['rate']:.1%}，每次命中平均潜在损失 {x['loss_bb']:.2f} BB，优先分 {x['score']:.3f}。"
                lines.append(text+x["reason"]+"。")
            for e in x["examples"][:5]:
                info = (f"第 {e['seq']} 步，{e['move']} 对比 {e['alternative']}，保守下界 {e['lower_bb']:.2f} BB"
                        if "alternative" in e else e["reason"])
                lines.append(f"  - {e['ref']}，{info}")
    return "\n".join(lines)
