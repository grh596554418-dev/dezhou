"""Measure what is lost when the largest mixed weight becomes one pure row."""
from math import fsum,isfinite


def measure(matrix,policy,lead,physical):
    if (not matrix or len(matrix)!=len(policy) or not 0<=lead<len(matrix)
            or not 0<physical<=len(matrix[0]) or any(len(r)!=len(matrix[0]) for r in matrix)
            or any(not isfinite(x) for r in matrix for x in r)
            or abs(fsum(policy)-1)>1e-7 or any(not isfinite(x) or x< -1e-9 for x in policy)):
        raise ValueError("Expected aligned finite game and strategy")
    mixture=[fsum(p*x for p,x in zip(policy,col)) for col in zip(*matrix)]
    def compare(n):
        floors=[min(r[:n]) for r in matrix]
        worst=min(mixture[:n])
        single=floors[lead]
        best=max(floors)
        return dict(mixed_floor=worst,lead_floor=single,best_single_floor=best,
                    best_singles=[i for i,x in enumerate(floors) if best-x<=1e-8],
                    mixed_minus_lead=worst-single,best_single_minus_lead=best-single,
                    mixed_minus_best_single=worst-best,lead_worst_column=matrix[lead].index(single),
                    mixture_worst_column=mixture.index(worst))
    return dict(lead=lead,weight=policy[lead],support=[i for i,p in enumerate(policy) if p>1e-8],
                mixture=mixture,neutral_difference=mixture[0]-matrix[lead][0],
                full=compare(len(mixture)),physical=compare(physical),has_stress=len(mixture)>physical)


def attach(data,audit,ev,lines):
    if audit["method"]!="restricted_maximin":
        return
    base=data["baseline"]
    report=measure(base["payoff"],base["solution"]["policy"],ev["leader_policy"],
                   audit["scenario100"]["scenario_count"])
    full=report["full"]
    ev["collapse151"]=report
    lines.append(f"单一建议审查 · 当前主选占 {report['weight']:.1%}，"
                 f"混合策略在整张矩阵的最低 EV 为 {full['mixed_floor']:.2f}，"
                 f"只使用主选时为 {full['lead_floor']:.2f}，差额 {full['mixed_minus_lead']:+.2f} 筹码。")
    lines.append(f"各单项中最高的最低 EV 为 {full['best_single_floor']:.2f}，"
                 f"比当前主选高 {full['best_single_minus_lead']:.2f}。"
                 "只描述有限情景中的差额，不能据此推断实际盈亏。")
    if report["has_stress"]:
        lines.append(f"固定原策略权重并去掉抽样压力列后，混合减单一主选的最低 EV 差额为 "
                     f"{report['physical']['mixed_minus_lead']:+.2f} 筹码。")
