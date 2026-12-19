"""Evidence strength for a single matched response; no inference from seat identity."""
from math import isfinite


def describe(row):
    v=row.get("personal_validation") or {}
    p=row.get("personal_weight",0)
    g=row.get("net_group_weight",0)
    personal=p>0 and bool(row.get("chosen_personal"))
    group=g>0 and bool(row.get("chosen_group"))
    a,b=v.get("peer_brier"),v.get("personal_brier")
    gain=a-b if all(type(x) in (int,float) and isfinite(x) for x in (a,b)) else None
    checked=bool(personal and row.get("identity_confirmed") and v.get("status")=="validated"
                 and v.get("split")=="earlier_disjoint_sources" and v.get("shared_source") is False
                 and v.get("training_hands",0)>=8 and v.get("peer_hands",0)>=12
                 and v.get("holdout_hands",0)>=4 and gain is not None and gain>0)
    flags=[]
    if personal:
        tier="validated" if checked else "unverified"
        title="个人通过异源留出" if checked else "个人验证记录不完整"
        if checked:
            flags.append(f"留出{v['holdout_hands']}手，预测误差下降{gain:.4f}")
            if v.get("holdout_sources")==1:
                flags.append("留出仅一组来源，跨桌稳定性未知")
    elif group:
        tier,title="group","仅群体参考"
    else:
        tier,title="generic","仅通用响应"
    for name,label,used in (("group","群体",group),("personal","个人",personal)):
        if used:
            if row.get(name+"_sources")==1:
                flags.append(label+"单一来源，权重减半")
            if row.get(name+"_unknown_depth"):
                flags.append(label+"含未知深度，降低权重")
            if row.get("chosen_"+name)!="exact_depth":
                flags.append(label+"未完全匹配筹码和情境")
    if row.get("excluded_shared_events"):
        flags.append(f"剔除同手群体机会{row['excluded_shared_events']}次")
    return dict(tier=tier,validated=checked,brier_gain=gain if checked else None,
                text="证据强度 · "+" · ".join([title,*flags]))
