"""Aggregate realized layers of simulated paths. Never import unrevealed live cards."""
from collections import Counter


class Tracker:
    def __init__(self,choices,hero):
        self.counts={k:Counter() for k in choices}
        self.examples={}
        self.hero=hero

    def observe(self,choice,draw,pots,fees,later,refund):
        counts=self.counts[choice]
        counts["side"]+=1
        counts["refund"]+=refund
        counts["later"]+=int(bool(later))
        counts["max_layers"]=max(counts["max_layers"],len(pots))
        for count,events in later:
            name={3:"flop",4:"turn",5:"river"}[count]
            counts[name]+=1
            if any(k in ("RAISE","ALL_IN","BET") for _,k,_ in events):
                counts[name+"_bet"]+=1
        for p,f in zip(pots[1:],fees[1:],strict=True):
            counts["side_gross"]+=p.gross
            counts["side_rake"]+=f
            if self.hero in p.eligible:
                counts["eligible_net"]+=p.gross-f
        if choice not in self.examples:
            self.examples[choice]=dict(draw=draw,refund=refund,
                streets=[c for c,_ in later],layers=[
                    dict(gross=p.gross,rake=f,eligible=list(p.eligible))
                    for p,f in zip(pots,fees,strict=True)])

    def finish(self,plans,samples):
        return [dict(plan=list(k),samples=samples,counts=dict(self.counts[k]),
                     example=self.examples.get(k)) for k in plans]


def attach(data,ev,lines):
    stats=data["baseline"].get("sidepots154")
    if not stats:
        return
    rows=[]
    for candidate,raw,item in zip(ev["candidates"],data["actions"],stats,strict=True):
        c=item["counts"]
        n=c.get("side",0)
        if (item["plan"]!=[candidate["plan"],candidate["target"]] or
                item["samples"]!=data["samples"] or n!=raw["trace"]["side_pot_paths"]
                or not 0<=c.get("later",0)<=n<=data["samples"]):
            raise ValueError("Side-pot audit does not match sampled action")
        rows.append(dict(item,eligible_net_mean=c.get("eligible_net",0)/n if n else None))
    index=ev["leader_policy"]
    ev["sidepots154"]=dict(lead=index,rows=rows)
    lead=rows[index]
    n=lead["counts"].get("side",0)
    lines.append(f"多人边池 · 主选 {data['samples']} 条模拟路径中 {n} 条出现边池。")
    if not any(x["example"] for x in rows):
        return
    if not n:
        index=max(range(len(rows)),key=lambda j:rows[j]["counts"].get("side",0))
        lead=rows[index]
        action=ev["candidates"][index]
        from .review95 import _name
        lines.append(f"以下为出现边池次数最多的候选{_name(action)}，仅供对照。")
    c=lead["counts"]
    lines.append(f"边池样本 {c['side']} 条，其中 {c['later']} 条进入后续街行动。"
                 f"本方可争的边池净额平均 {lead['eligible_net_mean']:.2f} 筹码，不等于预计赢取金额。")
    labels=(("flop","翻牌"),("turn","转牌"),("river","河牌"))
    details=[f"{label}有下注 {c.get(k+'_bet',0)}/{c[k]}" for k,label in labels if c.get(k)]
    if details:
        lines.append("后续街参与路径 · "+" · ".join(details))
    e=lead["example"]
    summary=" · ".join(f"{'主池' if i==0 else '边池'+str(i)} {p['gross']} 抽 {p['rake']} "
                        f"可争座位 {'/'.join(map(str,p['eligible']))}" for i,p in enumerate(e["layers"]))
    lines.append(f"模拟第 {e['draw']} 次 · {summary} · 未匹配退回 {e['refund']}。")
