"""Measure only local response mixing; neither EV nor an alternative full policy."""
from .confidence147 import describe


def measure(book,key,choice,prior,peers,mixed,roll):
    row=book.get((key,choice))
    if row is None:
        row=book[key,choice]=[0,0.,0.,0.,0,0]
    row[0]+=1
    row[1]+=prior
    row[2]+=peers
    row[3]+=mixed
    row[4]+=(roll<prior)!=(roll<mixed)
    row[5]+=(roll<peers)!=(roll<mixed)


def bind(models,book):
    for key,row in models.items():
        for branch in row["action_uses"]:
            value=book.get((key,(branch["action"],branch["target"])))
            if value:
                n,base,group,personal,changed,own=value
                branch["effect148"]=dict(n=n,prior_fold=base/n,group_fold=group/n,
                   mixed_fold=personal/n,changed=changed,personal_changed=own)


def usage(data,selected):
    report=dict(schema=148,stage="before_action_guards",contexts=[],included=0,
                lead=0,personal=0,group=0,comparison_only=0,changes=0,personal_changes=0)
    group=personal=0.
    for row in (data.get("history_responses") or {}).values():
        if row.get("model")!="calibration77":
            continue
        for branch in row.get("action_uses",()):
            effect=branch.get("effect148")
            if not effect:
                continue
            n=effect["n"]
            if not branch["included"]:
                report["comparison_only"]+=n
                continue
            lead=(branch["action"],branch["target"])==selected
            item=dict(seat=row["seat"],action=branch["action"],target=branch["target"],lead=lead,
                      group_weight=row["net_group_weight"],personal_weight=row["personal_weight"],
                      tier=describe(row)["tier"],street=row["street"],size=row["size"],
                      kind=row["kind"],active=row["active"],depth=row.get("depth"),
                      prior_call=row["prior_call"],**effect)
            report["contexts"].append(item)
            report["included"]+=n
            report["lead"]+=lead*n
            report["personal"]+=(item["personal_weight"]>0)*n
            report["group"]+=(item["group_weight"]>0)*n
            report["changes"]+=item["changed"]
            report["personal_changes"]+=item["personal_changed"]
            group+=(item["group_fold"]-item["prior_fold"])*n
            personal+=(item["mixed_fold"]-item["group_fold"])*n
    n=report["included"]
    report.update(group_delta=group/n if n else None,personal_delta=personal/n if n else None)
    return report


def detail(report):
    if not report["included"]:
        return "入选候选未记录历史响应混合，范围画像单独核算。"
    return (f"历史响应混合 · 候选共{report['included']}次，首选{report['lead']}次，另有未选计划{report['comparison_only']}次\n"
            f"平均弃牌概率变化 · 群体{report['group_delta']*100:+.2f}个百分点，"
            f"再加个人{report['personal_delta']*100:+.2f}个百分点\n"
            f"同一随机数下，混合前后跨过弃牌阈值{report['changes']}次。"
            "统计限本街已混合节点、后续规则校验之前，不能推断建议变化或实际收益。")


def record(data,replay,decision,frame):
    ready=decision.get("source")=="estimate" and decision.get("status")=="ready"
    outcome=data.get("impact148") if ready else None
    return dict(schema=148,frame=frame,decision_frame=replay["frame"],hand=replay["hand_id"],
                status=decision.get("status"),source=decision.get("source"),usage=outcome,
                ranges=sorted(str(s) for s,r in (data.get("ranges") or {}).items()
                    if ready and (r.get("calibrated_models") or r.get("show_samples") or
                        any((t.get("preflop") or {}).get("own_raise_size_modeled") for t in r.get("route",())))))
