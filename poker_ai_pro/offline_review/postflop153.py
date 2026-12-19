"""Postflop diagnostics from the complete public menu, including off-screen rows."""
from .stability110 import analyze


def attach(data,audit,ev,lines,name):
    street=data.get("street")
    if street not in ("flop","turn","river"):
        return
    facts=data["baseline"]["settlement95"]
    players=len(facts["dealt"])-len(facts["folded"])
    rows=ev["candidates"]
    passive=next((i for i,r in enumerate(rows) if r["action"] in ("CALL","CHECK")),None)
    if passive is None:
        return
    prior=rows[passive]
    pair=analyze(data,rows,passive,None)["sampling"]
    by_index={r["rival"]:r for r in pair.get("comparisons",())}
    physical=(audit.get("scenario100") or {}).get("scenario_count",0)
    matrix=data["baseline"].get("payoff",[])
    ref_name=name(prior)
    title={"flop":"翻牌","turn":"转牌","river":"河牌"}[street]
    lines.append(f"{title}专项 · {players} 人尚未弃牌 · 按中性总 EV 与{ref_name}对比，单位为筹码。")
    comparisons=[]
    for i,r in enumerate(rows):
        if i==passive:
            continue
        chip=r["chip_ev"]-prior["chip_ev"]
        squid=r["squid_ev"]-prior["squid_ev"]
        gap=r["total_ev"]-prior["total_ev"]
        span=[matrix[i][k]-matrix[passive][k] for k in range(physical)]
        model=[min(span),max(span)] if span else None
        p=by_index.get(i)
        interval=[p["low"],p["high"]] if p and p["se"] else None
        check="给定范围已枚举" if pair["status"]=="enumerated" else "无可用配对区间"
        if interval:
            check=f"配对区间 [{interval[0]:+.2f}, {interval[1]:+.2f}]"
        if model:
            check+=f" · 情景差值 [{model[0]:+.2f}, {model[1]:+.2f}]"
        lines.append(f"{name(r)} · 总差 {gap:+.2f} · {check}")
        comparisons.append(dict(index=i,chip=chip,squid=squid,total=gap,paired_interval=interval,
                                model_bounds=model,model_crosses_zero=bool(model and model[0]<0<model[1])))
    ev["postflop153"]=dict(street=street,players=players,reference=passive,
                           plan=prior["plan"],comparisons=comparisons,physical_columns=physical)
