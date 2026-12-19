"""Immutable per-hand receipts and a read-only coverage view for earlier recordings."""
from collections import Counter
from contextlib import closing
import json
from pathlib import Path

from .. import batch115 as files
from ..history import store
from . import archive82, import183


def _check(ok,message):
    if not ok:
        raise ValueError(message)


def _row(group,decision,origin):
    status=decision["status"]
    _check(status in ("inserted","duplicate","confirmed","pending","blocked"),
           "整手入库返回了未知状态")
    history_id=decision.get("history_id")
    if status in ("inserted","confirmed"):
        _check(type(history_id) is int and history_id>0,"入库成功缺少历史编号")
    evidence={k:group[k] for k in ("issues","route_status","identity_status",
              "settlement_status","bridges","next_boundary","prior_calls265") if k in group}
    if group.get("opening"):
        evidence["opening_frame"]=group["opening"].get("opening")
    return dict(number=group["number"],parts=group["parts"],digests=group["digests"],
                start=group["start"],end=group["end"],origin=origin,status=status,
                reason=decision["reason"],history_id=history_id,
                evidence=evidence)


_HELD_CATEGORIES=("complete_pending","missing_opening","unfinished","conflict","unclassified")


def _conflict(row):
    # A veto can also mean a holdout, weak evidence or uncertain identity.
    # Keep ambiguous vetoes out of the contradiction count.
    if row["status"]!="blocked":
        return False
    reason=row["reason"]
    return (not any(tag in reason for tag in ("缺失、冲突","未见冲突","未发现冲突","无法排除冲突"))
            and any(token in reason for token in (
        "冲突","不一致","不符","不再一致","证据已变更","身份绑定重复",
        "相同片段证据指向不同帧范围","已有片段摘要对应的帧范围发生变化")))


def _category(row,parts,first,last,total):
    """Disjoint presentation categories. Never feed these into the import guard."""
    if row["status"]=="inserted":
        return "inserted"
    if row["status"] in ("duplicate","confirmed"):
        return "existing"
    if _conflict(row):
        return "conflict"
    if (row["evidence"].get("source_mismatch") or row["start"]!=parts[0]["start"]
            or row["end"]!=parts[-1]["end"] or
            any(not isinstance(p.get("reasons"),list) or not isinstance(p.get("terminal"),list)
                for p in parts) or any(p["terminal"] for p in parts[:-1])):
        return "unclassified"
    a,b=parts[0],parts[-1]
    opening=row["evidence"].get("opening_frame")
    missing="opening_missing" in a["reasons"]
    unfinished="end_of_video_without_settlement" in b["reasons"]
    if any("end_of_video_without_settlement" in p["reasons"] for p in parts[:-1]):
        return "unclassified"
    if missing:
        return "missing_opening" if first and not unfinished and opening is None else "unclassified"
    if unfinished:
        return ("unfinished" if last and not b["terminal"] and not b.get("receipt") and
                row["evidence"].get("settlement_status")!="verified" else "unclassified")
    terminal=b["terminal"]
    opened=(type(opening) is int and a["start"]<=opening<=a["end"])
    if opening is None and len(parts)==1 and a.get("basis")=="observed_route_and_receipt":
        opened=len(a.get("receipt") or [])>=2
    if (opened and len(row["evidence"].get("bridges") or [])==len(parts)-1 and
            len(terminal)>=2 and all(type(i) is int and b["start"]<=i<total for i in terminal)
            and sorted(set(terminal))==terminal and terminal[0]>=(opening or a["start"])):
        return "complete_pending"
    return "unclassified"


def _pack(state,primary,rows,*,whole=None,backup=None,reused=False):
    """An immutable map, separate from both the original queue and the hand ledger."""
    _check(all(primary[k]==state[k] for k in ("video_sha256","frames_sha256")),
           "分类依据未绑定本场录像或时间轴")
    parts={str(p["id"]):p for g in primary["groups"] for p in g["parts"]}
    fragments={}
    for number,row in enumerate(rows,1):
        _check(number==row["number"] and row["parts"] and
               len(row["parts"])==len(row["digests"]),"整手序号或证据缺失")
        row["category"]=_category(row,[parts[str(key)] for key in row["parts"]],
                                  number==1,number==len(rows),state["total"])
        for key,digest in zip(row["parts"],row["digests"]):
            p=parts[str(key)]
            _check(str(key) not in fragments,"原片段重复计入整手")
            fragments[str(key)]=dict(number=number,main=[p["start"],p["end"]],sha256=digest,
                original_status=p["status"],status=row["status"],history_id=row["history_id"])
    _check(len(parts)==len(fragments)==sum(len(g["parts"]) for g in primary["groups"]),
           "整手清单与原片段数不一致")
    counts=Counter(r["status"] for r in rows)
    stats={k:counts[k] for k in ("inserted","confirmed","duplicate","pending","blocked")}
    stats.update(existing=counts["confirmed"]+counts["duplicate"],held=counts["pending"]+counts["blocked"])
    categories=Counter(r["category"] for r in rows)
    stats.update({k:categories[k] for k in _HELD_CATEGORIES})
    _check(sum(stats[k] for k in _HELD_CATEGORIES)==stats["held"] and
           stats["inserted"]+stats["existing"]+stats["held"]==len(rows),"整手分类计数不一致")
    return dict(schema=263,role="coverage_only" if reused else "whole_import_receipt",
                video_sha256=state["video_sha256"],frames_sha256=state["frames_sha256"],
                primary_sha256=files._digest(primary),whole_sha256=files._digest(whole) if whole else None,
                counts=stats,groups=rows,fragments=fragments,backup=backup,reused=reused)


def build(video,state,summary183,whole,result,*,original_coverage=None,primary_backup=None):
    primary=import183._bound(video,state,summary183)
    rows=[]
    for raw,group in zip(primary["groups"],whole["groups"],strict=True):
        _check(raw["number"]==group["number"] and [p["id"] for p in raw["parts"]]==group["parts"]
               and (raw["start"],raw["end"])==(group["start"],group["end"]),
               "入库整手与原始分组不一致")
        if group["status"]=="verified":
            part,=raw["parts"]
            rows.append(_row(group,(original_coverage or {}).get(group["number"],part),"primary"))
        else:
            rows.append(_row(group,result["decisions"][group["number"]],"whole"))
    _check(sum(r["status"]=="inserted" and r["origin"]=="whole" for r in rows)==result["inserted"],
           "整手入库新增数与回执不符")
    _check(sum(r["status"]=="inserted" and r["origin"]=="primary" for r in rows)==summary183["inserted"],
           "原始入库新增数与回执不符")
    return dict(_pack(state,primary,rows,whole=whole,backup=result.get("backup")),
                primary_backup=primary_backup)


def primary_coverage(video,state,history,index,summary183,whole):
    """An older, longer reviewed hand can cover a verified but blocked shorter receipt."""
    from . import coverage263
    data=import183._bound(video,state,summary183)
    groups=import183._bound(video,state,index)["hands"]
    matches={}
    with closing(store.connect(Path(history),read_only=True)) as db:
        db.execute("BEGIN")
        for raw,g,idx in zip(data["groups"],whole["groups"],groups,strict=True):
            if g["status"]!="verified" or raw["parts"][0]["status"]!="blocked":
                continue
            found=coverage263.lookup(db,Path(video),state,dict(g,status="pending"),idx)
            if found and found["status"]=="duplicate" and found.get("history_id"):
                matches[g["number"]]=found
    return matches


def publish(video,data):
    path=Path(video).with_name("import263-"+files._digest(data)[:16]+".json")
    if not path.exists():
        files.publish(path,data)
    _check(files._digest(files.read(path))==files._digest(data),"整手入库回执回读失败")
    return dict(status="completed",path=str(path),reused=data["reused"],groups=len(data["groups"]),
                fragments=len(data["fragments"]),backup=data["backup"],
                primary_backup=data.get("primary_backup"),**data["counts"])


def _regroup(index,confirmed):
    """Use only contiguous, exact main-frame spans. Legacy fragment ids can be different."""
    flat=[(g,p) for g in index["hands"] for p in g["parts"]]
    spans=[(p["start"],p["end"]) for _,p in flat]
    _check(len(set(spans))==len(flat),"原录像有重复片段范围")
    lookup={span:i for i,span in enumerate(spans)}
    owner={}
    for key,parts in confirmed.items():
        wanted=[tuple(p["main"]) for p in parts]
        if wanted and all(span in lookup for span in wanted):
            left=lookup[wanted[0]]
            _check(wanted==spans[left:left+len(wanted)],"历史整手覆盖不连续")
            for i in range(left,left+len(wanted)):
                _check(i not in owner,"同一录像片段对应多个历史编号")
                owner[i]=key
    a=0
    while a<len(flat):
        original=flat[a][0]
        b=a+1
        while (b<len(flat) and owner.get(b)==owner.get(a) and
               (a in owner or flat[b][0]["number"]==original["number"])):
            b+=1
        parts=[p for _,p in flat[a:b]]
        yield dict(original,parts=parts,start=spans[a][0],end=spans[b-1][1]),owner.get(a)
        a=b


def _primary(db,replay,part,sha):
    from . import dedup143
    key=part.get("history_id")
    if part["status"] not in ("inserted","confirmed","duplicate"):
        return part
    row=db.execute("""SELECT h.*,s.sha256 FROM hands h JOIN sources s ON s.id=h.source_id
                      WHERE h.id=? AND h.review_status='verified' AND s.platform='wepoker'""",(key,)).fetchone()
    source=replay.execute("SELECT * FROM hands WHERE id=? AND review_status='verified'",
                          (part["id"],)).fetchone()
    raw=json.loads(row["raw_json"]) if row else {}
    if (row and source and store.digest(raw)==row["content_hash"] and raw.get("sha256")==row["sha256"]
            and (part["status"]!="inserted" or row["sha256"]==sha)
            and (row["sha256"]!=sha or dedup143.span(raw)==dedup143.span(json.loads(source["raw_json"])))
            and dedup143.equivalent(replay,source,db,row)
            and dedup143.roster(db,key,db)==tuple(tuple(r) for r in db.execute(
                "SELECT seat,player_id FROM roster WHERE hand_id=? AND dealt IS NOT 0 ORDER BY seat",(key,)))):
        return dict(status="duplicate",history_id=key,reason="复用原归档，历史记录已核实")
    return dict(status="blocked",reason="上次入库编号已无法核对，需检查历史库")


def _previous_proofs(video,state,previous,primary,index):
    """Old evidence can be compared to live database rows. It cannot authorize an import."""
    if not previous.get("import263") or previous.get("reused"):
        return {}
    receipt=import183._bound(video,state,previous["import263"])
    whole=import183._bound(video,state,previous["whole262"])
    _check(receipt.get("role")=="whole_import_receipt" and receipt["schema"]==263 and
           whole["schema"]==262 and receipt["whole_sha256"]==files._digest(whole) and
           receipt["primary_sha256"]==files._digest(primary) and whole["index_sha256"]==files._digest(index),
           "原整手回执与录像证据不匹配")
    prior={}
    for row,g in zip(receipt["groups"],whole["groups"],strict=True):
        _check(all(row[k]==g[k] for k in ("number","parts","digests","start","end")),
               "原整手回执与原分组不符")
        prior[tuple(g["parts"])]=(row,g)
    return prior


def recheck(video,state,archive_db,history,previous=None):
    """Read-only. Reused reports cannot authorize an insert, even if a candidate looks ready."""
    from . import coverage263
    video=Path(video)
    archive82.verify_files(video,state)
    previous=previous or state["result"]
    primary=import183._bound(video,state,previous["import183"])
    index=import183._bound(video,state,previous["hands178"])
    prior=_previous_proofs(video,state,previous,primary,index)
    times=[]
    if any(a.get("kind")=="call" and a.get("amount") is None
           for _,proof in prior.values() for a in (proof.get("route") or {}).get("actions",[])):
        times=[t for t,_ in archive82.read_evidence(video,state)]
    by_id={p["id"]:p for g in primary["groups"] for p in g["parts"]}
    rows=[]
    with closing(store.connect(Path(history),read_only=True)) as db, \
            closing(store.connect(Path(archive_db),read_only=True)) as replay:
        db.execute("BEGIN")
        replay.execute("BEGIN")
        confirmed=coverage263.confirmed_parts(db,state)
        for number,(idx,owner) in enumerate(_regroup(index,confirmed),1):
            idx["number"]=number
            digests=[]
            fragments={}
            for p in idx["parts"]:
                found=replay.execute("""SELECT h.raw_json,h.content_hash FROM hands h JOIN sources s
                    ON s.id=h.source_id WHERE h.id=? AND s.sha256=?""",
                    (p["id"],state["video_sha256"])).fetchone()
                _check(found,"未找到同源原片段")
                raw=json.loads(found["raw_json"])
                _check(store.digest(raw)==found["content_hash"] and
                       raw.get("capture93",{}).get("frames_sha256")==state["frames_sha256"] and
                       all((p[k]==raw[v]==by_id[p["id"]][k]) for k,v in (("start","start"),("end","end_frame"))),
                       "复用原片段证据或帧范围不一致")
                digests.append(found["content_hash"])
                fragments[p["id"]]=raw
            ids=[p["id"] for p in idx["parts"]]
            group=dict(number=number,start=idx["start"],end=idx["end"],parts=ids,
                       digests=digests,status="pending")
            old,proof=prior.get(tuple(ids),({},{}))
            if proof and any(proof[k]!=group[k] for k in ("digests","start","end")):
                decision=dict(status="blocked",reason="上次复核所用的原片段证据已变更")
            elif len(ids)==1 and idx["parts"][0]["status"]=="verified" and owner is None:
                decision=_primary(db,replay,by_id[ids[0]],state["video_sha256"])
            else:
                # In particular, cross-source duplicates require fresh comparison of
                # the full route, player ownership, balances and settlement.
                if proof:
                    group=coverage263.prior_calls(dict(proof,number=number),idx,state,fragments,times)
                decision=coverage263.lookup(db,video,state,group,idx)
                if not decision:
                    decision=(old if old.get("status") in ("blocked","pending") else
                              dict(status="pending",reason="历史库未找到完整覆盖，保留原片段待审"))
                if owner is not None and decision.get("history_id")!=owner:
                    decision=dict(status="blocked",reason="历史整手与本次原片段证据不一致")
                if decision["status"]=="duplicate" and owner is None:
                    row=db.execute("""SELECT h.raw_json,s.sha256 FROM hands h JOIN sources s ON s.id=h.source_id
                                      WHERE h.id=? AND h.review_status='verified' AND s.platform='wepoker'""",
                                   (decision["history_id"],)).fetchone()
                    saved=json.loads(row["raw_json"]) if row else {}
                    if not row or saved.get("sha256")!=row["sha256"] or (
                            saved.get("hashes",{}).get("video.mp4")!=row["sha256"]):
                        decision=dict(status="blocked",reason="异源历史牌局与原录像摘要不符")
            if old.get("status") in ("inserted","confirmed","duplicate") and (
                    decision.get("status")!="duplicate" or decision.get("history_id")!=old.get("history_id")):
                decision=dict(status="blocked",reason="上次覆盖的历史编号与牌局证据不再一致")
            row=_row(group,decision,"reuse")
            if any(by_id[k].get("reasons")!=raw.get("pending_reasons",[]) or
                   by_id[k].get("terminal")!=raw.get("terminal_frames") for k,raw in fragments.items()):
                row["evidence"]["source_mismatch"]=True
            rows.append(row)
    return _pack(state,primary,rows,reused=True)


def reuse(video,state,archive_db,history,previous):
    """Refresh counts only. Never send a stored report into an import function."""
    from . import session185
    from types import SimpleNamespace
    result=dict(previous,reused=True,inserted=0,skipped=previous["inserted"]+previous["skipped"])
    if not previous.get("hands178") or not previous.get("import183"):
        return result
    view=recheck(video,state,archive_db,history,previous)
    summary=publish(video,view)
    result.update(import263=summary,pending=summary["held"],skipped=summary["existing"])
    # Keep the original Chinese receipt when the set of covered hands has not changed.
    prior=previous.get("session185",{})
    unchanged=False
    if previous.get("import263") and prior.get("status")=="completed" and Path(prior["path"]).is_file():
        before=import183._bound(video,state,previous["import263"])
        def covered(report):
            return [(r["parts"],r["history_id"],r["status"],r.get("category"),r["reason"])
                    if r["status"] in ("blocked","pending") else
                    (r["parts"],r["history_id"],"covered",bool(r.get("category")))
                    for r in report["groups"]]
        unchanged=covered(view)==covered(before)
    if unchanged:
        text=session185.summary263(view["counts"],state.get("isolated185") is True,True)
        result["session185"]=dict(prior,summary=text,coverage263=True)
    else:
        marks=[SimpleNamespace(ns=t) for t,_ in archive82.read_evidence(video,state)]
        result["session185"]=session185.publish(video,state,previous["import183"],
                                    dict(status="not_needed"),marks,coverage=view)
    return result
