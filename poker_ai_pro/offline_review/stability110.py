"""Decision review only. Compare the displayed pure action to all public rivals."""
from math import isclose, isfinite
from statistics import NormalDist

from ..adaptive97 import ALPHA
from ..paired71 import LOOKS
from ..sampling76 import GROUP, critical
from ..scenario100 import TIE


def _scale(low, high):
    # One ledger chip describes scale only. It is not an economic cutoff,
    # a model prior, or a new eligibility rule.
    if low >= 1:
        return "at_least_one_chip"
    if high is None:
        return "unknown"
    return "below_one_chip" if high < 1 else "crosses_one_chip"


def _critical(pairing, n, plan_count):
    groups = pairing["groups"]
    count = plan_count*(plan_count-1)//2
    if (pairing["samples"]!=n or pairing["group_size"]!=GROUP or groups*GROUP!=n
            or groups<20 or len(pairing["pairs"])!=count or not count):
        raise ValueError("Missing independent groups")
    adaptive = pairing.get("adaptive97")
    looks = LOOKS
    recorded = pairing["critical"]
    if adaptive:
        grid = adaptive["grid"]
        last = adaptive["trace"][-1]
        if (n not in grid or sorted(set(grid))!=list(grid) or adaptive["groups"]!=groups
                or adaptive["samples"]!=n or last["samples"]!=n or adaptive["pairs"]!=count):
            raise ValueError("Adaptive endpoint disagrees with observations")
        looks = len(grid)
        recorded = last["critical"]
    cutoff = critical(NormalDist().inv_cdf(1-ALPHA/(2*looks*count)),groups)
    if not isclose(recorded,cutoff,abs_tol=1e-10,rel_tol=1e-10):
        raise ValueError("Incorrect paired critical value")
    return cutoff,looks


def _sampling(data, rows, selected, gap):
    if data["baseline"]["method"]=="conditional_enumeration":
        return dict(status="enumerated",low=gap,high=gap,scale=_scale(gap,gap))
    pairing = data.get("paired71")
    if not pairing:
        return dict(status="unavailable",scale="unknown")
    plans = [(r["plan"],r["target"]) for r in rows]
    raw = [tuple(p) for p in pairing.get("plans",plans)]
    if len(set(raw))!=len(raw) or len(set(plans))!=len(plans):
        raise ValueError("Ambiguous plan mapping")
    indices = [raw.index(p) for p in plans]
    cutoff,looks = _critical(pairing,data["samples"],len(raw))
    pairs = {(p["i"],p["j"]):p for p in pairing["pairs"]}
    if len(pairs)!=len(pairing["pairs"]):
        raise ValueError("Repeated contrast")
    comparisons = []
    a = indices[selected]
    for i,b in enumerate(indices):
        if i==selected:
            continue
        pair = pairs[min(a,b),max(a,b)]
        delta = pair["delta"] if b<a else -pair["delta"]
        se = pair["se"]
        if (type(se) not in (float,int) or not isfinite(se) or se<0 or not isfinite(delta)
                or not all(isclose(pair[key],pair["delta"]+sign*pairing["critical"]*se,
                                   abs_tol=1e-6,rel_tol=1e-10)
                           for key,sign in (("low",-1),("high",1)))
                or not isclose(delta,rows[i]["total_ev"]-rows[selected]["total_ev"],
                               abs_tol=1e-6,rel_tol=1e-10)):
            raise ValueError("Paired contrast differs from neutral EV")
        width = cutoff*se
        if not isfinite(abs(delta)+width):
            raise ValueError("Nonfinite contrast interval")
        comparisons.append(dict(rival=i,delta=delta,se=se,
                                low=delta-width if se else None,high=delta+width if se else None))
    # A simultaneous bound on max_i(EV_i - EV_selected), including self.
    # A constant observed pair cannot certify the absence of rare paths.
    unresolved = [p["rival"] for p in comparisons if not p["se"]]
    low = max([0.]+[p["low"] for p in comparisons if p["se"]])
    upper = max((p for p in comparisons if p["se"]),key=lambda p:p["high"],default=None)
    high = None if unresolved else max(0.,upper["high"] if upper else 0.)
    status = ("behind" if low>0 else "no_variation" if unresolved else
              "ahead" if upper and upper["high"]<0 else "overlap")
    return dict(status=status,groups=pairing["groups"],group_size=GROUP,looks=looks,
                critical=cutoff,low=low,high=high,scale=_scale(low,high),
                no_variation=unresolved,comparisons=comparisons)


def analyze(data, rows, selected, scenario):
    gap = max(r["total_ev"] for r in rows)-rows[selected]["total_ev"]
    result = dict(lead=selected,neutral_gap=gap,model=None)
    try:
        result["sampling"] = _sampling(data,rows,selected,gap)
    except (ValueError,TypeError,IndexError,KeyError,ArithmeticError,AttributeError):
        result["sampling"] = dict(status="inconsistent",scale="unknown")
    if scenario:
        # Only physical columns verified by scenario100. Deep-price sampling
        # stress is synthetic and must not be counted as a response change.
        matrix = data["baseline"]["payoff"]
        effects = []
        for j,col in enumerate(scenario["columns"]):
            rival = max(range(len(rows)),key=lambda i:matrix[i][j])
            diff = matrix[rival][j]-matrix[selected][j]
            effects.append(dict(column=j,odds=col["odds"],speed=col["speed"],
                                rival=rival,gap=diff if diff>TIE else 0.))
        worst = max(effects,key=lambda r:r["gap"])
        result["model"] = dict(disagreement=scenario["sensitive"],reason=scenario["primary"],
                               worst=worst,scale=_scale(worst["gap"],worst["gap"]),
                               columns=len(effects))
    return result


def describe(report, rows, name):
    sample = report["sampling"]
    status = sample["status"]
    reason = {"unavailable":"未提供分组配对数据。","inconsistent":"配对数据不一致，未估算区间。",
              "enumerated":"给定范围已枚举。","behind":"有候选在中性估算下领先。",
              "ahead":"中性估算下主选领先。","overlap":"样本尚不能分出中性领先项。",
              "no_variation":"部分配对未见波动，仍无法排除罕见结果。"}[status]
    lines = ["主选稳定性 · "+reason]
    if "groups" in sample:
        low,high = sample["low"],sample["high"]
        span = f"[{low:.3g}, {high:.3g}]" if high is not None else f"下界 {low:.3g}，上界未知"
        scale = {"below_one_chip":"不足 1 筹码","at_least_one_chip":"至少 1 筹码",
                 "crosses_one_chip":"能否达到 1 筹码尚不确定","unknown":"证据不足"}[sample["scale"]]
        lines.append(f"{sample['groups']} 组 × {sample['group_size']} 次，"
                     f"配对校正后中性机会损失近似区间 {span}（{scale}）。")
        observed = [p for p in sample["comparisons"] if p["se"]]
        if observed:
            criterion = "low" if low>0 else "high"
            pair = max(observed,key=lambda x:x[criterion])
            lines.append(f"配对示例 · {name(rows[pair['rival']])}减主选 "
                         f"{pair['delta']:+.3g}，近似区间 [{pair['low']:+.3g}, {pair['high']:+.3g}]。")
    if report["model"]:
        model = report["model"]
        worst = model["worst"]
        line = f"模型情景 · {model['columns']} 组假设"+("没有共同最高项。" if model["disagreement"] else "有共同最高项。")
        if worst["gap"]:
            conditions = f"继续与弃牌比值 ×{worst['odds']:g}"
            if worst["speed"]!=1:
                conditions += f"，获鱼速度 ×{worst['speed']:g}"
            line += f"主选最多落后{name(rows[worst['rival']])} {worst['gap']:.3g} 筹码（{conditions}）。"
        lines.append(line)
    lines.append("仅比较本次候选单项，抽样区间不含模型偏差。")
    return lines
