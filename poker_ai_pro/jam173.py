"""One deep-price stress, measured against a common non-deep alternative.

Compare costs within the *same* paired trajectories. The model already has
two opposing response-odds columns, so we keep them in the game unchanged.
This is a sensitivity exercise, not observed call frequency or an interval
for the selected strategy.
"""
from math import isclose, isfinite

from .confidence76 import leader


def _pair(pairs, i, j, delta, scale):
    key = min(i,j), max(i,j)
    row = pairs[key]
    se, d = row["se"], row["delta"]
    if (type(se) not in (float,int) or not isfinite(se) or se<0 or
            not isclose(d if i<j else -d,delta,abs_tol=1e-6) or
            not isclose(row["low"],d-scale*se,abs_tol=1e-6) or
            not isclose(row["high"],d+scale*se,abs_tol=1e-6)):
        raise ValueError("Invalid direct sampling contrast")
    return se


def compare(plans, matrix, columns, pairing, eligible, pressure):
    """Use only information in the current policy game. Never read the deal."""
    jam = next((i for i,p in enumerate(plans) if p[0]=="ALL_IN" and eligible[i]),None)
    if jam is None:
        return None
    # A common benchmark preserves equal treatment of comparable raises.
    # Choose the highest worst-case pure non-deep payoff before sampling stress.
    rival = max((i for i,use in enumerate(eligible) if not use),
                key=lambda i:(min(matrix[i]),matrix[i][0],plans[i][0] in ("CHECK","CHECK_FREE")))
    ids = pressure["plan_indices"]
    pairs = {(p["i"],p["j"]):p for p in pairing["pairs"]}
    if len(pairs)!=len(pairing["pairs"]):
        raise ValueError("Duplicate paired differences")
    old = [x if use else 0. for x,use in zip(pressure["full_deduction"],eligible,strict=True)]
    new = old.copy()
    direct = []
    for i,use in enumerate(eligible):
        if not use:
            continue
        gap = matrix[i][0]-matrix[rival][0]
        se = _pair(pairs,ids[i],ids[rival],gap,pressure["critical"])
        # Zero empirical variation does not justify removing previous stress.
        if se>0:
            new[i] = se*pressure["critical"]
        direct.append(dict(index=i,delta=gap,se=se,retained_reference=not se))
    where = {tuple(c):k for k,c in enumerate(columns)}
    response = []
    for odds in (.8,1.,1.25):
        j = where[odds,1.]
        response.append(dict(column=j,odds=odds,gap=matrix[jam][j]-matrix[rival][j]))
    return dict(method="paired_vs_non_deep_maximin",jam=jam,rival=rival,
                direct=direct,reference_charge=old,charge=new,response=response,
                model_only=True,replaced=new!=old)


def stress(matrix, charges):
    return [row+[row[0]-cost] for row,cost in zip(matrix,charges,strict=True)]


def check(base, plans, matrix, pairing, eligible, pressure):
    """Rebuild costs from the original pairs and certify the historical solve."""
    from .cert59 import verify
    risk = base["sampling_risk"]
    evidence = risk.get("jam173")
    if base.get("panel_version",0)<173 and "jam173" not in risk and "reference173" not in risk:
        return None
    expected = compare(plans,matrix,base["columns"][:len(matrix[0])],pairing,eligible,pressure)
    if evidence!=expected:
        raise ValueError("Invalid all-in pressure comparison")
    previous = risk.get("reference173")
    if not expected or not expected["replaced"]:
        if "reference173" in risk:
            raise ValueError("Unexpected previous stress solution")
        return None
    game = stress(matrix,expected["reference_charge"])
    verify(game,dict(previous,primal=previous["policy"]))
    if (previous["method"]!="restricted_maximin" or previous["formal"] is not False or
            not isclose(previous["value"],(previous["lower"]+previous["upper"])/2,abs_tol=1e-9)):
        raise ValueError("Invalid previous stress solution")
    return expected["charge"]


def summary(base):
    """Call only after verify81. Indices use original, untruncated action order."""
    risk = base.get("sampling_risk") or {}
    study = risk.get("jam173")
    if not study:
        return None
    before = after = risk["lead"]
    if study["replaced"]:
        matrix = [r[:risk["scenario_count"]] for r in base["payoff"]]
        rows = [dict(action=a) for a,_ in base["actions"]]
        before = leader(rows,stress(matrix,study["reference_charge"]),risk["reference173"])
    return dict(study,before=base["actions"][before],after=base["actions"][after],
                changed=before!=after,alternative=base["actions"][study["rival"]])


def describe(study, rows, name):
    jam = study["jam"]
    alternative = name(rows[study["rival"]])
    gaps = "、".join(f"{p['gap']:+.2f}" for p in study["response"])
    old, new = study["reference_charge"][jam],study["charge"][jam]
    note = ("首选改变" if study["changed"] else "首选未变")
    if next(r for r in study["direct"] if r["index"]==jam)["retained_reference"]:
        note += "，未观察到配对波动，沿用原压力"
    return (f"全下与{alternative}的模型 EV 差 · 对手继续与弃牌的比值分别乘以  0.8、1、1.25 时依次为 {gaps} 筹码。"
            f"全下抽样压力从 {old:.2f} 到 {new:.2f}，仅计一次，{note}。")
