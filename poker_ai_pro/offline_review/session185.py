"""Chinese, read-only recording summary. Generated on the archive worker."""
from bisect import bisect_left, bisect_right
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

from . import import183


_STATUS = {"inserted":"新增", "confirmed":"实时入库已复核", "duplicate":"重复，未新增",
           "blocked":"拦截，待复核", "pending":"待审"}
_CATEGORIES = {"inserted":"新增","existing":"已在库","complete_pending":"完整待审",
               "missing_opening":"缺开局","unfinished":"结尾未结算","conflict":"冲突",
               "unclassified":"未分类"}
_WHY = {
    "wagers_unconfirmed_on_some_frames":"部分帧投入不清",
    "capture_gap":"采集间断",
    "amount":"行动金额缺失或不一致",
    "surface_unconfirmed":"牌桌画面暂时无法确认",
    "lineup_changed":"座位发生变化",
    "opening_missing":"缺少开局",
    "settlement_caption_without_verified_winner_or_payout":"无法完整核实赢家和收池金额",
    "winner_credit_or_net_unconfirmed":"收池或净赢未核实",
    "settlement_verified_identity_or_game_pending":"结算通过，仍需核对身份或桌规",
    "unconfirmed_recorded_identity160":"座位身份未确认",
    "end_of_video_without_settlement":"录像结束前未见完整结算",
    "dealer_changed":"庄位发生变化",
    "room_changed":"牌桌发生变化",
    "board":"公共牌不连续",
    "order":"行动顺序无法确定",
    "pot":"底池不一致",
}
_READ = {"repeated":"多帧净赢一致", "single":"仅一帧读到净赢",
         "conflict":"净赢读数冲突", "unread":"净赢未读清"}
_DEFER = {"budget":"超出本次复核帧数", "uncovered":"未覆盖整手",
          "source_break":"途中采集间断", "no_extra_frames":"没有更多帧"}


def _why(code):
    return _WHY.get(code.removeprefix("invalid_completion: ").removeprefix("capture93_"),
                    "牌局证据有缺口，需人工核对")


def _intervals(spans):
    return "、".join(str(a) if a==b else f"{a}–{b}" for a,b in spans)


def _part(p,covered=False):
    status = _STATUS[p["status"]]
    if covered and p["status"] in ("blocked","pending"):
        status = "已由整手覆盖，以下为原片段记录"
    if p.get("history_id"):
        status += f"（库内编号 {p['history_id']}）"
    lines = [f"  片段 {p['id']} · 第 {p['start']}–{p['end']} 帧 · {status}"]
    board = p["board"] or "未记录公共牌"
    lines.append(f"    庄位 {p['dealer'] or '未知'} · {board} · 观察到 {p['actions']} 条行动记录")
    if p["receipt"] and p["basis"]=="observed_route_and_receipt":
        result = "行动与收池核验通过"
    elif p["caption"]:
        c = p["caption"]
        result = f"横幅显示 {c['seat']} 号位净赢 {c['net']}"
        if c["stack_increase"] is not None:
            result += f"，后手增加 {c['stack_increase']}"
        result += "，仅供复核"
    elif p["terminal"]:
        result = "看到结算横幅，收池未核实"
    else:
        result = "未见完整结算"
    lines.append("    "+result)
    failure = p.get("first_failure")
    if failure:
        lines.append(f"    首个疑点在第 {failure['frame']} 帧，{_why(failure['reason'])}")
    unknown = [str(i) for i in p.get("unconfirmed_seats",[]) if type(i)==int and 1<=i<=9]
    if unknown and not covered:
        lines.append("    身份待核对的座位为 "+"、".join(unknown)+" 号")
    causes = list(dict.fromkeys(_why(r) for r in p["reasons"]))
    if not covered or p["status"] not in ("blocked","pending"):
        lines.append("    "+("，".join(causes) if causes and p["status"]=="pending" else p["reason"]))
    return lines


def summary263(counts,isolated,reused=False):
    target = "副本" if isolated else "目标历史库"
    prefix=("只读核对 · " if reused else "")+target
    if _CATEGORIES.keys()<=counts.keys():
        return prefix+" · ".join(f"{label} {counts[key]} 手" for key,label in _CATEGORIES.items()
                                if key!="unclassified" or counts[key])
    return (prefix+f"新增 {counts['inserted']} 手 · 已在库 {counts['existing']} 手 · "
            f"待审 {counts['pending']} 手 · 拦截 {counts['blocked']} 手")


def _final(row):
    status = "已在库" if row["status"] in ("duplicate","confirmed") else _STATUS[row["status"]]
    status = _CATEGORIES.get(row.get("category"),status)
    if row.get("category") in ("missing_opening","unfinished"):
        status = "起止残局 · "+status
    if row.get("history_id"):
        status += f"（库内编号 {row['history_id']}）"
    reason=row["reason"]
    for street,name in (("preflop","翻前"),("flop","翻牌"),("turn","转牌"),("river","河牌")):
        reason=reason.replace(street,name)
    lines=[f"  整手结果 · {status} · {reason}"]
    proof=row["evidence"]
    if row["origin"]=="whole":
        lines.append("  "+" · ".join(label+("已核实" if proof.get(key)==value else "待核")
                       for label,key,value in (("行动","route_status","complete"),
                                               ("身份","identity_status","verified"),
                                               ("结算","settlement_status","verified"))))
        if proof.get("bridges"):
            lines.append("  已核对主录像断点 "+_intervals(x["primary"] for x in proof["bridges"]))
        boundary=proof.get("next_boundary")
        if boundary and boundary.get("frames"):
            lines.append("  收池及下一手边界核对帧 "+"、".join(map(str,boundary["frames"])))
    return lines


def render(data, review, secondary, marks, isolated, *, coverage=None):
    counts = data["counts"]
    groups = data["groups"]
    held = sum(any(p["status"] in ("pending","blocked") for p in g["parts"]) for g in groups)
    label = "隔离重查 · 只写入副本，正式库未变" if isolated else "录像归档 · 本次核验结果"
    target = "副本" if isolated else "目标历史库"
    summary = (f"{target}新增 {counts['inserted']} 手 · 实时已核对 {counts['confirmed']} 手 · "
               f"重复 {counts['duplicate']} 段 · 待审 {held} 组")
    lines = [label,summary,
        f"主录像共 {len(marks)} 帧，记录 {sum(counts.values())} 段，整理为 {len(groups)} 组。"
        f"其中 {counts['pending']} 段证据不足，{counts['blocked']} 段被拦截。",
        "每组可能属于同一手。分组和二次复读只供核对，片段保留原有边界。"]
    final={}
    if coverage is not None:
        final={r["number"]:r for r in coverage["groups"]}
        c=coverage["counts"]
        summary=summary263(c,isolated,coverage["reused"])
        if coverage["reused"]:
            parts={p["id"]:p for g in groups for p in g["parts"]}
            groups=[dict(r,parts=[parts[key] for key in r["parts"]],links=[],pair=[])
                    for r in coverage["groups"]]
            label="只读核对 · 本次未写入历史库"
        detail=(f"其中起止残局 {c['missing_opening']+c['unfinished']} 组，均保留待审。"
                if _CATEGORIES.keys()<=c.keys() else
                f"其中待核 {c['pending']} 组，拦截 {c['blocked']} 组。")
        lines=[label,summary,
               f"主录像共 {len(marks)} 帧，原始 {sum(counts.values())} 段，核对为 {len(groups)} 手。"
               f"合计待审 {c['held']} 组。"+detail,
               f"原始记录中 {counts['pending']} 段证据不足，{counts['blocked']} 段被拦截。"
               "同一手的片段只计一次，已由整手覆盖的片段保留原始证据。"]
    live = [row for row in data["live"] if row["status"]!="confirmed"]
    if live:
        summary += f" · 实时待核 {len(live)} 手"
        lines[1] = summary
    for item in live:
        lines.append(f"实时记录 {item['live_id']} 待核对 · {item['reason']}")
    if review["status"]=="completed":
        lines.append(f"二次复核共读 {review.get('scanned',0)} 帧。")
        if review.get("mode")=="primary_only":
            lines.append("只复读了主录像，没有可用的独立录像。")
        else:
            lines.append(f"独立录像有 {review.get('verified',0)} 个核验候选，仅用来复核证据。")
        if secondary.get("primary_deferred"):
            lines.append(f"另有 {secondary['primary_deferred']} 个主录像复核帧未读。")
        bridges=secondary.get("bridges",[])
        if bridges:
            frames=sum(c["frames"] for c in bridges)
            seen=sum(c["selected"] for c in bridges)
            lines.append(f"优先复读 {len(bridges)} 个片段断点，端点之间覆盖 {seen}/{frames} 帧。"
                         "断点仅供核验，不能据此合并入库。")
            for c in bridges:
                note=_DEFER.get(c.get("reason")) or f"已读 {c['selected']}/{c['frames']} 帧"
                lines.append(f"  主片 {c['left']} → {c['right']}，{note}。")
        for key,label in (("remaining_primary","主片"),("remaining","连续片")):
            if secondary.get(key):
                lines.append(f"{label}首轮未读帧段 "+_intervals(secondary[key]))
        if review.get("queued") and review.get("path"):
            lines.append("首轮结束，仍有 "+str(review["queued"])+" 帧可续读。"
                         "在项目目录运行下列命令逐页续读，替换场次目录后使用，已读取的页会自动跳过。")
            lines.append('python -m poker_ai_pro.offline_review.review182 "场次目录/video.mp4" '+
                         '"场次目录/'+Path(review["path"]).name+'" --resume')
    elif review["status"]=="failed":
        lines.append("二次复核异常，以下仅列出主录像结果。")
    elif not coverage or not coverage["reused"]:
        lines.append("本次无需二次复核。")
    lines.append("时间从首帧起算，帧号从 0 开始。行动记录可能包含盲注或不完整的动作。")
    indices = sorted(r["frame"] for r in secondary.get("landmarks",[]))
    deferred = {r["number"]:r for r in secondary.get("deferred",[])}
    receipts = {r["number"]:r for r in secondary.get("receipts",[])}
    for group in groups:
        n = group["number"]
        a,b = group["start"],group["end"]
        m,s = divmod((marks[a].ns-marks[0].ns)//1_000_000_000,60)
        pair = " ".join(group["pair"]) or "底牌未确定"
        lines.extend(["",f"第 {n} 组 · {m:02d}:{s:02d} · {pair} · {len(group['parts'])} 段"])
        if n in final:
            lines.extend(_final(final[n]))
        if any(link["interrupted"] for link in group["links"]):
            lines.append("  片段间有采集间断，无法据此补全动作。")
        reread = bisect_right(indices,b)-bisect_left(indices,a)
        if reread or n in receipts:
            note = f"  组内复读 {reread} 帧"
            if n in receipts:
                check = receipts[n]
                note += " · 结算复读"+_READ.get(check["status"],"未确认")
                if check["status"] in ("single","repeated"):
                    for seat,net in enumerate(check.get("net") or [],1):
                        if type(net) in (int,float):
                            note += f"，{seat} 号位 {net:+}"
                note += "，仅供复核"
            lines.append(note)
        if n in deferred:
            d=deferred[n]
            label="独立录像部分复核" if d.get("selected") else "独立录像未完整复核"
            lines.append("  "+label+" · "+_DEFER.get(d["reason"],"证据不足"))
        for p in group["parts"]:
            lines.extend(_part(p,n in final and final[n]["status"] in ("inserted","duplicate","confirmed")))
    return summary,"\n".join(lines)+"\n"


def publish(video,state,report,review,marks,*,coverage=None):
    """Reporting failures cannot change the result of an already committed import."""
    try:
        data = import183._bound(video,state,report)
        secondary = import183._bound(video,state,review) if review.get("path") else {}
        isolated = state.get("isolated185") is True
        summary,body = render(data,review,secondary,marks,isolated,coverage=coverage)
        blob = body.encode("utf-8-sig")
        name = "逐手复核-"+sha256(blob).hexdigest()[:16]+".txt"
        path = Path(video).with_name(name)
        if not path.exists():
            temp = path.with_name(uuid4().hex+".tmp")
            try:
                temp.write_bytes(blob)
                temp.replace(path)
            finally:
                temp.unlink(missing_ok=True)
        if path.read_bytes()!=blob:
            raise ValueError("中文报告回读失败")
        return dict(status="completed",summary=summary,path=str(path),isolated=isolated,
                    coverage263=coverage is not None)
    except Exception as exc:
        return dict(status="failed",summary="中文逐手报告生成失败",error=type(exc).__name__)
