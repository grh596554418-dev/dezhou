"""Cross-check whole-hand candidates after finalization. No database writes."""
from bisect import bisect_left, bisect_right
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from .. import batch115 as files
from ..history import store
from . import archive82, balance264, continuous176, handlinks261, hands178, route262, settlement262


def _require(test, message):
    if not test:
        raise ValueError(message)


def _report(video, state, descriptor, schema):
    path = Path(descriptor["path"])
    _require(path.resolve().parent == video.resolve().parent, "清单路径不属于本次录像")
    data = files.read(path)
    _require(data.get("schema") == schema and
             all(data.get(k) == state[k] for k in ("video_sha256", "frames_sha256")), "清单来源不匹配")
    return data


def _load(db, sha, group, state):
    previous = -1
    parts = []
    rooms = set()
    for p in group["parts"]:
        row = db.execute("""SELECT h.*,s.sha256 FROM hands h JOIN sources s ON h.source_id=s.id
                            WHERE h.id=? AND s.sha256=?""", (p["id"],sha)).fetchone()
        _require(row is not None, "没有对应回放片段")
        raw = json.loads(row["raw_json"])
        cap = raw.get("capture93") or {}
        _require(store.digest(raw) == row["content_hash"] and raw["sha256"] == sha and
                 cap.get("frames_sha256") == state["frames_sha256"] and
                 row["button_seat"] == p["dealer"] == group["parts"][0]["dealer"] and
                 raw["start"] == p["start"] and raw["end_frame"] == p["end"] and
                 previous < p["start"] <= p["end"] < state["total"], "片段范围、庄位或来源冲突")
        if parts:
            left = parts[-1]["raw"]
            _require(not left["terminal_frames"] and cap.get("reason") not in handlinks261.HARD_CUTS
                     and not handlinks261.HARD_STOPS.intersection(left["pending_reasons"]),
                     "跨越收池或换桌")
        if cap.get("room"):
            rooms.add(cap["room"])
        _require(len(rooms)<=1, "跨房间片段")
        previous = p["end"]
        parts.append(dict(raw=raw, content_hash=row["content_hash"], mode=row["mode"],
                          settlement=json.loads(row["settlement_json"] or "null")))
    return parts


def _bridge(group, parts, times, clocks, auxiliary):
    """Audit the actual missing interval, not the nominal first/last frame numbers."""
    stamps, reads = clocks
    result = []
    for left,right in zip(parts, parts[1:]):
        a,b = left["raw"]["end_frame"],right["raw"]["start"]
        interval = f"断点 {a}–{b}"
        _require(0<=a<b<len(times) and all(0<q-p<2_000_000_000
                 for p,q in zip(times[a:b],times[a+1:b+1])), interval+" 主片时钟间断")
        lo,hi = bisect_right(stamps,times[a]),bisect_left(stamps,times[b])
        _require(0<lo<hi<len(stamps), interval+" 无连续片覆盖")
        _require(all(q[1]==p[1]+1 and p[2:]==q[2:] and 0<q[0]-p[0]<2_000_000_000
                 for p,q in zip(reads[lo-1:hi],reads[lo:hi+1])), interval+" 连续片断源")
        first,last = left["raw"]["observations"][-1],right["raw"]["observations"][0]
        _require(first["frame"]==a and last["frame"]==b and
                 handlinks261._funds(first,last) is True, interval+" 两端筹码不闭合")
        valid = 0
        for i in range(lo,hi):
            obs=auxiliary.get(i)
            _require(obs and obs["capture_ns"]==stamps[i],interval+f" 缺连续片第{i}帧")
            _require(not obs.get("boundary") and not obs.get("banner") and
                     obs.get("status")!="lobby" and obs.get("dealer") in
                     (None,group["parts"][0]["dealer"]), interval+" 连续片换桌或换手")
            cards = last["board"]
            for j,card in enumerate(obs.get("board") or []):
                _require(not card or (j<len(cards) and cards[j]==card), interval+" 连续片公共牌冲突")
            if obs["status"]=="ok" and obs.get("pot") is not None:
                _require(first["pot"]<=obs["pot"]<=last["pot"], interval+" 连续片底池冲突")
                valid+=1
        _require(valid,interval+" 无法核对连续片底池")
        result.append(dict(primary=[a,b],continuous=[lo,hi-1],pot_frames=valid,
                           pot_delta=last["pot"]-first["pot"]))
    return result


def _boundary(group,parts,info,route,following,times,landmarks,receipt):
    """Observe a late receipt twice and independently reconstruct the next opening.

    Never substitute a predicted payment for the on-screen stack. In particular
    a simultaneous increase at the winner's own seat is ambiguous.
    """
    if not following:
        return {}
    nxt,items = following
    first,stop = group["end"],nxt["start"]
    dealer,button = (g["parts"][0]["dealer"] for g in (group,nxt))
    left,right = parts[-1]["raw"],items[0]["raw"]
    previous,new = (r["capture93"] for r in (left,right))
    if (new["reason"] in handlinks261.HARD_CUTS or
            handlinks261.HARD_STOPS.intersection(left["pending_reasons"]) or
            previous.get("room") != new.get("room") or
            button!=route262.after(dealer,info["dealt"])[0] or
            not 0<stop-first<=120 or times[stop]-times[first]>10_000_000_000):
        return {}
    rows = [r for item in items for r in item["raw"]["observations"]]
    try:
        opening=route262.prepare(rows,button,[info["unit"],2*info["unit"]])
    except ValueError:
        return {}
    balances = list(opening["stacks"])
    if None in balances and receipt.get("status")=="repeated":
        reset=balance264.reset(group,parts,nxt,items,opening,times,landmarks)
        if reset:
            return dict(number=nxt["number"],frames=reset["frames"][:3],balances=reset["balances"],
                        paid=reset["balances"],between_hands={},opening=opening["opening"],
                        net_required=True,ante_reset=True,reset264=reset,
                        stack_frames=opening["stack_frames"],digests=[p["content_hash"] for p in items])
    stable=receipt.get("stable_stacks") or []
    from_tail=[]
    if len(stable)==9 and all(map(route262.amount,stable)):
        for seat,value in enumerate(balances,1):
            if value is None:
                from_tail.append(seat)
                balances[seat-1]=stable[seat-1]
    departed=set(info["dealt"])-set(opening["dealt"])
    allin={e["seat"] for e in route["actions"] if e["basis"]=="sole_allin_debit262"}
    if (not departed<=allin or not set(opening["dealt"])<=set(info["dealt"]) or
            not all(map(route262.amount,balances))):
        return {}
    seen,layouts,rooms = [], set(), set()
    board=(group["parts"][-1].get("board") or "").split(",")
    changed=False
    for i in range(first,stop):
        row=landmarks.get(i)
        if (not row or row["capture_ns"]!=times[i] or
                not 0<times[i+1]-times[i]<2_000_000_000 or
                row["status"]=="lobby" or row.get("room_change") or
                row.get("squid_animation") or row.get("transfers") or
                row["dealer"] not in (None,dealer,button) or
                (changed and row["dealer"]==dealer)):
            return {}
        if row.get("layout"):
            layouts.add(row["layout"])
        if row.get("room"):
            rooms.add(row["room"])
        if len(layouts)>1 or len(rooms)>1:
            return {}
        changed |= row["dealer"]==button
        if changed or row["status"]!="ok":
            continue
        if any(card and (j>=len(board) or card!=board[j]) for j,card in enumerate(row["board"])):
            return {}
        if row["banner"] is True:
            seen.append((i,row["stack_candidates"]))
    folded={a["seat"] for a in route["actions"] if a["kind"]=="fold"}
    for (i,before),(j,after) in zip(seen,seen[1:]):
        if j!=i+1 or not all(map(route262.amount,before)):
            continue
        # When the full credit is visible for just one frame, require the
        # immediately following frame to debit exactly every new ante.
        ante_reset=(before==balances and after==[x-(info["unit"] if s in opening["dealt"] else 0)
                                                for s,x in enumerate(balances,1)])
        if ante_reset:
            after=before
        if after!=balances:
            continue
        extras = {s:b-a for s,(a,b) in enumerate(zip(before,after),1) if a!=b}
        # A change outside poker must be separate from the payout, visible at
        # a folded seat, and still present after reversing the new forced bets.
        if extras and (len(extras)!=1 or not extras.keys()<=folded or
                       next(iter(extras.values()))<=0):
            continue
        if set(from_tail).intersection(extras):
            continue
        return dict(number=nxt["number"],frames=[i,j],balances=balances,paid=before,from_tail=from_tail,
                    between_hands=extras,opening=opening["opening"],ante_reset=ante_reset,
                    stack_frames=opening["stack_frames"],digests=[p["content_hash"] for p in items])
    # A visible credit backed by a repeated net and independently repeated
    # next-hand opening does not require guessing the intermediate animation.
    if receipt.get("status")=="repeated" and not from_tail:
        for i,visible in seen:
            if visible==balances and landmarks[i]["dealer"]==dealer:
                return dict(number=nxt["number"],frames=[i],balances=balances,paid=visible,
                            between_hands={},opening=opening["opening"],net_required=True,
                            stack_frames=opening["stack_frames"],digests=[p["content_hash"] for p in items])
    return {}


def _receipt(group, receipt, parts, candidates, info, stop, boundary=None):
    """A solver's expected payout is not a credit. Demand an observed terminal and receipt."""
    final = parts[-1]["raw"]
    terminal = final["terminal_frames"]
    tail = receipt.get("tail_frames") or []
    _require((len(terminal)>=2 or len(tail)>=2 or boundary) and
             all(group["start"]<=f<stop for f in terminal+tail+receipt.get("frames",[])),
             "未见同手完整收池画面")
    _require(receipt.get("status")!="conflict", "净赢提示冲突")
    credit = final.get("observed_winner_credit")
    saved = parts[-1]["settlement"]
    direct = bool(saved and credit and final["review_basis"]=="observed_route_and_receipt"
                  and len(terminal)==2 and len(final.get("receipt_frames",[]))==2)
    nets = {i:x for i,x in enumerate(receipt.get("net") or [],1) if x is not None}
    if boundary and boundary.get("net_required"):
        _require(len(nets)==1 and len(set(receipt.get("frames",[])))>=2, "缺少重复净赢提示")
    observed = final.get("observed_winner_net")
    if observed:
        _require(nets.get(observed["seat"],observed["net"])==observed["net"], "净赢提示冲突")
        nets[observed["seat"]]=observed["net"]
    _require(len(nets)<=1, "多席净赢，需逐池或平分核验")
    start = info["stacks"]
    _require(all(route262.amount(x) for x in start), "缺少开局筹码，座位"+
             "、".join(str(i) for i,x in enumerate(start,1) if x is None))
    stable = receipt.get("stable_stacks") or [None]*9
    _require(len(stable)==9 and all(v is None or (
             len(set(receipt.get("stack_frames",{}).get(str(i),[])))>=2 and
             set(receipt["stack_frames"][str(i)])<=set(tail)) for i,v in enumerate(stable,1)),
             "无法核对收池读数来源")
    matches = []
    failures = []
    for hand in candidates:
        winner = hand["winner"]
        if nets and nets!={winner:hand["net"]}:
            continue
        if direct and any(hand[k]!=saved.get(k) for k in
                          ("streets","board","button","winner","net","pot","payout","refund","blinds","undealt")):
            continue
        rows = [r for r in final["observations"] if r.get("stack_candidates") and
                r.get("pot_display_candidate")==hand["pot"]+hand["refund"]]
        if direct:
            rows = [r for r in rows if r["frame"]==credit["before_frame"]]
        paid = hand["payout"] + hand["refund"]
        after = list(stable)
        if direct:
            _require(credit["seat"] == winner and credit["before"]+paid==credit["after"]
                     and credit["credit"]==paid and credit["after_frame"] in final["receipt_frames"]
                     and terminal[0]<=credit["after_frame"]<stop and rows and
                     rows[-1]["stack_candidates"][winner-1]==credit["before"], "到账明细和原始帧冲突")
            after = list(rows[-1]["stack_candidates"])
            after[winner-1] = credit["after"]
            _require(all(v is None or v == after[i] or
                         (i==winner-1 and v==credit["before"]) for i,v in enumerate(stable)),
                     "收池后各座筹码与复读冲突")
        elif boundary:
            after = boundary["balances"]
            settled = boundary["paid"]
            original = list(settled)
            original[winner-1]-=paid
            if not any(r["stack_candidates"][winner-1]==original[winner-1] and
                       all(v is None or original[i]==v for i,v in enumerate(r["stack_candidates"]))
                       for r in rows[-3:]):
                continue
            if any(v is not None and v not in (original[i],settled[i],after[i])
                   for i,v in enumerate(stable)):
                continue
            if boundary["between_hands"]:
                hand=dict(hand,between_hands=boundary["between_hands"])
        else:
            if len(after)!=9 or not all(route262.amount(x) for x in after):
                continue
            if not rows or not any(r["stack_candidates"][winner-1]==after[winner-1]-paid
                                   for r in rows[-3:]):
                continue
        try:
            verified = settlement262.validate(hand,start,after)
        except ValueError as exc:
            failures.append(str(exc))
            continue
        matches.append((hand,after,verified))
    if not matches and not failures:
        if boundary:
            paid=boundary["paid"]
            for hand in candidates:
                seat=hand["winner"]
                if nets and seat not in nets:
                    continue
                expected=hand["net"]
                actual=paid[seat-1]-start[seat-1]
                if actual!=expected:
                    failures.append(f"{seat}号单赢应净{expected}，实变{actual}，差额{actual-expected:+d}，"
                                    "须核对分池、保险或手间转入证据")
        else:
            missing=[str(s) for s in info["dealt"] if stable[s-1] is None]
            if missing:
                failures.append("收池后余额缺失，座位"+"、".join(missing))
    _require(len(matches)==1, failures[0] if failures else "未获得唯一一致的收池及各座余额")
    return matches[0]


def _one(video,state,history,group,parts,mode,blinds,times,clocks,auxiliary,receipt,stop,
         cache,following,landmarks,previous=None):
    from . import roster262
    number = group["number"]
    entry=dict(number=number,start=group["start"],end=group["end"],mode=mode,
               parts=[p["id"] for p in group["parts"]],digests=[p["content_hash"] for p in parts],
               status="pending",route_status="pending",settlement_status="pending",
               identity_status="pending",issues=[])
    if group["status"] == "verified":
        return dict(entry,status="verified",reason="原始片段已核验，沿用原入库流程")
    if mode not in ("standard","classic_squid") or any(p["mode"] and p["mode"]!=mode for p in parts):
        entry["issues"].append("缺少一致的玩法证据")
    squid_seen = any(p["raw"].get("classic_squid") for p in parts)
    dealer = group["parts"][0]["dealer"]
    rows = [r for p in parts for r in p["raw"]["observations"]]
    entry["links"] = group["links"]
    if "end_of_video_without_settlement" in parts[-1]["raw"]["pending_reasons"]:
        entry["issues"].append("录像结束，手牌尚未结算")
    try:
        _require(rows and all(a["frame"]<b["frame"] for a,b in zip(rows,rows[1:])), "原始观察帧序异常")
        info = route262.prepare(rows,dealer,blinds)
        if previous and None in info["stacks"]:
            prior,items=previous
            reset=balance264.reset(prior,items,group,parts,info,times,landmarks)
            if reset and all(v in (None,w) for v,w in zip(info["stacks"],reset["balances"])):
                entry["previous264"]=dict(reset,number=prior["number"],
                                          digests=[p["content_hash"] for p in items])
                for seat in reset["repaired"]:
                    info["stacks"][seat-1]=reset["balances"][seat-1]
                    info["stack_frames"][str(seat)]=reset["frames"][-2:]
        entry["opening"] = info
        roster = roster262.resolve_hand(video,state,group,history,info["dealt"],cache=cache)
        entry.update(identity_status=roster["status"],roster=roster)
        if roster["status"]!="verified":
            entry["issues"].append("身份未核实，座位"+"、".join(map(str,roster["missing"])))
        entry["bridges"] = _bridge(group,parts,times,clocks,auxiliary)
        try:
            route = route262.rebuild(rows,dealer,info)
            entry["route"] = route
            candidates = route262.derive(rows,dealer,route,info)
            entry.update(route_status="complete",streets=candidates[0]["streets"],
                         board=candidates[0]["board"],receipt=receipt)
            boundary = _boundary(group,parts,info,route,following,times,landmarks,receipt)
            entry["next_boundary"] = boundary
            hand,after,proof = _receipt(group,receipt,parts,candidates,info,stop,boundary)
        except ValueError:
            from . import finish266
            if (entry["issues"] or mode!="classic_squid" or not following or
                    not finish266.eligible(parts,info,receipt)):
                raise
            result = finish266.resolve(video,state,group,parts,times,clocks,auxiliary,
                                       landmarks,info,stop,following,receipt)
            hand,after,proof = result["hand"],result["boundary"]["balances"],result["proof"]
            squid_seen |= result["classic_squid"]
            entry.update(route_status="complete",route=result["route"],streets=hand["streets"],
                         board=hand["board"],receipt=receipt,next_boundary=result["boundary"],
                         finish266=result["evidence"])
        entry.update(settlement_status="verified",review=hand,stacks_before=info["stacks"],
                     balances_after=after,validation=proof)
    except (ValueError,KeyError,IndexError,TypeError) as exc:
        entry["issues"].append(str(exc))
    if mode=="classic_squid" and not squid_seen:
        entry["issues"].append("缺少实读鱿鱼证据")
    if not entry["issues"]:
        entry["status"]="ready"
    entry["reason"]="；".join(entry["issues"]) or "完整候选，等待入库核验"
    return entry


def build(video,state,archive,history,report178,review):
    """Read only. Recompute from the immutable primary database and bound review reports."""
    video,history=Path(video),Path(history)
    _require(archive.sha256==state["video_sha256"],"录像来源不符")
    index = _report(video,state,report178,178)
    groups = index["hands"]
    secondary = _report(video,state,review,182) if review.get("path") else {}
    times=[t for t,_ in archive82.read_evidence(video,state)]
    clocks=[]
    if secondary.get("mode")=="continuous":
        seal = continuous176.verify(video,state)
        _require(seal and all(seal[k]==secondary[k] for k in ("movie_sha256","index_sha256","count")),
                 "连续片复读来源不符")
        clocks=list(continuous176.rows(video))
    auxiliary={o["frame"]:o for o in secondary.get("auxiliary_rows",[])}
    receipts={r["number"]:r for r in secondary.get("receipts",[])}
    landmarks={r["frame"]:r for r in secondary.get("landmarks",[])}
    config=video.parent/"audit141"/"source.json"
    cfg=files.read(config) if config.exists() else {}
    if cfg:
        _require(cfg.get("video")==str(video.resolve()) and cfg.get("history")==str(history.resolve())
                 and cfg.get("kind")=="live_frame_stream", "桌规与来源不符")
    expected=list(hands178.fragments(archive))
    _require(sorted(expected,key=lambda p:p["start"])==[p for g in groups for p in g["parts"]],
             "片段遗漏、重复或回放库已变化")
    reads=([o[0] for o in clocks],clocks)
    results=[]
    cache={}
    with closing(store.connect(archive.db,read_only=True)) as db:
        db.execute("BEGIN")
        loaded=[(g,_load(db,archive.sha256,g,state)) for g in groups]
        for i,(g,parts) in enumerate(loaded):
            stop=groups[i+1]["start"] if i+1<len(groups) else len(times)
            following = loaded[i+1] if i+1<len(loaded) else None
            results.append(_one(video,state,history,g,parts,cfg.get("game"),cfg.get("blinds"),
                                times,reads,auxiliary,receipts.get(g["number"],{}),stop,cache,
                                following,landmarks,loaded[i-1] if i else None))
    result=dict(schema=262,role="whole_review_only",video_sha256=archive.sha256,
                frames_sha256=state["frames_sha256"],index_sha256=files._digest(index),
                secondary_sha256=files._digest(secondary),groups=results,
                complete=sum(r["status"]=="ready" for r in results),
                verified=sum(r["status"]=="verified" for r in results),
                pending=sum(r["status"]=="pending" for r in results))
    # Use string keys even for in-memory callers so a signed report round-trips exactly.
    return json.loads(json.dumps(result,ensure_ascii=False,allow_nan=False))


def publish_built(video,data):
    """Persist the same fresh in-memory review consumed by the import worker."""
    dest=Path(video).with_name("whole262-"+files._digest(data)[:16]+".json")
    if not dest.exists():
        files.publish(dest,data)
    _require(files.read(dest)==data,"整手复核结果回读失败")
    return dict(status="completed",path=str(dest),groups=len(data["groups"]),
                complete=data["complete"],pending=data["pending"],verified=data["verified"])


def publish(video,state,archive,history,report178,review):
    """A failed second opinion must not invalidate the already completed primary archive."""
    try:
        data=build(video,state,archive,history,report178,review)
        return publish_built(video,data)
    except (ValueError,TypeError,KeyError,IndexError,OSError,sqlite3.Error) as exc:
        return dict(status="failed",error=str(exc),complete=0)
