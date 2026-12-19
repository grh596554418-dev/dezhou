"""Read-only checks for complete hands, including previously reviewed fragments.

Replay IDs and observation digests may change on an independent decode. Frame
numbers are comparable only within the same movie and capture-time index.
"""
import json
from pathlib import Path
import re

from ..history import store
from . import dedup143, settlement262


_HANDS = """SELECT h.*,s.sha256,s.locator FROM hands h JOIN sources s ON h.source_id=s.id
            WHERE s.platform='wepoker' AND """


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _sha(s):
    return isinstance(s,str) and re.fullmatch("[a-f0-9]{64}",s)


def _ranges(spans):
    last = -1
    for a,b in spans:
        _require(type(a)==type(b)==int and last<a<=b,"主录像片段范围无效或重叠")
        last = b
    _require(last>=0,"缺少主录像范围")
    return spans


def _saved(row, state):
    """Validate the immutable envelope before trusting a prior mapping."""
    raw = json.loads(row["raw_json"])
    hashes = raw.get("hashes",{})
    _require(store.digest(raw)==row["content_hash"],"历史手牌内容摘要不符")
    _require(raw.get("sha256",row["sha256"])==hashes.get("video.mp4",row["sha256"])==
             row["sha256"]==state["video_sha256"],"原录像摘要冲突")
    frames = [x for x in (hashes.get("frames.jsonl"),raw.get("frames_sha256"),
                           (raw.get("capture93") or {}).get("frames_sha256")) if x is not None]
    if "parts" in raw or frames:
        _require(frames and set(frames)=={state["frames_sha256"]},"录像一致但时间轴摘要不符")
    if "parts" in raw:
        parts = raw["parts"]
        spans = _ranges([p["main"] for p in parts])
        _require(all(_sha(p["evidence_sha256"]) for p in parts) and
                 len({p["evidence_sha256"] for p in parts})==len(parts),"历史片段证据异常")
        interval = dedup143.span(raw)
        _require(interval and interval[0]<=spans[0][0] and interval[1]>=spans[-1][1],
                 "历史整手范围未覆盖全部片段")
    return raw


def confirmed_parts(db,state):
    """Return sealed part maps to regroup old indexes without replaying video."""
    out = {}
    for row in db.execute(_HANDS+"s.sha256=? ORDER BY h.id",(state["video_sha256"],)):
        if row["review_status"]!="verified":
            continue
        try:
            raw = _saved(row,state)
        except (TypeError,KeyError,AttributeError,IndexError) as exc:
            raise ValueError("历史手牌的来源或片段字段无效") from exc
        if raw.get("parts"):
            out[row["id"]] = raw["parts"]
    return out


def _evidence(group,index):
    parts = index["parts"]
    spans = _ranges([[p["start"],p["end"]] for p in parts])
    _require(all(group[k]==index[k] for k in ("number","start","end"))
             and group["start"]==spans[0][0] and group["end"]==spans[-1][1]
             and group["parts"]==[p["id"] for p in parts]
             and len(set(group["parts"]))==len(parts)==len(group["digests"])==len(set(group["digests"]))
             and all(_sha(v) for v in group["digests"]),"整手与当前主片段索引不一致")
    return spans


def _player(db,name):
    return store.resolve(db,"wepoker",name,suggest=False)["player_id"] if name else None


def _roster(db,key):
    return {str(r["seat"]):r for r in db.execute(
        "SELECT * FROM roster WHERE hand_id=? AND dealt IS NOT 0",(key,))}


def _events(db,key):
    return [tuple(e) for e in db.execute("""
        SELECT r.seat,e.street,e.kind,e.amount FROM events e
        LEFT JOIN roster r ON r.hand_id=e.hand_id AND r.ordinal=e.roster_ordinal
        WHERE e.hand_id=? ORDER BY e.seq""",(key,))]


def _actions(rows,amount="amount"):
    return [(a["player"],a["street"],a["kind"],a[amount]) for a in rows]


def prior_calls(group,index,state,fragments,times):
    """Reconstruct a missing amount only from its original signed replay rows.

    This is a read-only comparison view. A prior receipt never authorizes a
    new import, and a ledger amount is deliberately not an input here.
    """
    route=group.get("route") or {}
    actions=route.get("actions") or []
    missing=[i for i,a in enumerate(actions) if a.get("kind")=="call"
             and "amount" in a and a["amount"] is None]
    if not missing:
        return group
    from . import delay265
    spans=_evidence(group,index)
    corrected=list(actions)
    proof=[]
    for i in missing:
        event=actions[i]
        at=event.get("frame")
        if type(at)!=int:
            continue
        for j,(start,end) in enumerate(spans):
            if not start<=at<=end:
                continue
            raw=fragments[group["parts"][j]]
            _require(store.digest(raw)==group["digests"][j] and
                     raw.get("sha256")==state["video_sha256"] and
                     raw.get("capture93",{}).get("frames_sha256")==state["frames_sha256"] and
                     [raw["start"],raw["end_frame"]]==[start,end],
                     "延迟跟注的原始片段或时间轴不符")
            rows=raw.get("observations") or []
            frames=[r["frame"] for r in rows]
            if (at not in frames or not 0<=start<=end<len(times) or
                    not all(type(k)==int and start<=k<=end for k in frames)
                    or any(a>=b for a,b in zip(frames,frames[1:]))):
                break
            observations=[dict(row,capture_ns=times[row["frame"]]) for row in rows]
            updated=delay265.resolve(observations,dict(event))
            amount,money=updated.get("amount"),updated.get("money_frame")
            detail=updated.get("delay265",{})
            first,last=detail.get("previous"),detail.get("confirmation")
            if (type(amount)==int and amount>0 and type(money)==int and at<money<=end
                    and money in frames and all(updated[k]==event[k]
                       for k in ("seat","frame","street","kind"))
                    and first in frames and last in frames and first<at<money<last
                    and all(0<times[f]-times[f-1]<2_000_000_000 for f in range(first+1,last+1))
                    and not any(at<a["frame"]<=last for a in actions[i+1:])):
                corrected[i]=dict(event,amount=amount,money_frame=money)
                proof.append(dict(frame=at,money_frame=money,seat=event["seat"],amount=amount,
                                  fragment=group["parts"][j],sha256=group["digests"][j],
                                  evidence=detail))
            break
    if not proof:
        return group
    return dict(group,route=dict(route,actions=corrected),prior_calls265=proof)


def _ledger(db,row,raw):
    """Compare the sealed transcript against the actual seats and incremental events."""
    hand = raw["review"]
    before,after = raw["stacks_before"],raw["balances_at_next_boundary"]
    proof = settlement262.validate(hand,before,after)
    _require(hand==json.loads(row["settlement_json"]) and hand["button"]==row["button_seat"]
             and hand["blinds"]==[row["sb"],row["bb"]]
             and ",".join(hand["board"])==(row["board_raw"] or ""),"历史结算与原始牌谱不符")
    roster = _roster(db,row["id"])
    seats = {str(s) for s in range(1,10) if s not in hand.get("undealt",[])}
    _require(seats==roster.keys()==raw["observed_names"].keys(),"历史发牌座位不完整")
    for k,r in roster.items():
        _require(r["observed_name"]==raw["observed_names"][k] and r["player_id"]
                 and _player(db,r["observed_name"])==r["player_id"]
                 and r["stack_start"]==before[int(k)-1],"历史座位身份或起筹不符")
        _require(set((r["hole_cards_raw"] or "").split(","))-{""}==
                 set(hand.get("cards",{}).get(k,[])),"历史亮牌记录冲突")
    events = _events(db,row["id"])
    _require([x for x in events if x[2]!="refund"]==_actions(proof["actions"])==
             _actions(raw["actions"]) and
             [(x[0],x[3]) for x in events if x[2]=="refund"]==proof["refunds"],
             "历史行动增量或退回不符")
    return hand,proof,roster


def _compatible(db,row,raw,group,index):
    """Compare every available observation. Incomplete routes can omit actions."""
    _require(row["review_status"]=="verified","相交历史手尚未通过核验")
    hand,proof,roster = _ledger(db,row,raw)
    _require(group.get("mode") in (None,row["mode"]),"牌局模式冲突")
    for p in index["parts"]:
        board = (p.get("board") or "").split(",") if p.get("board") else []
        _require(p.get("dealer") in (None,hand["button"]) and board==hand["board"][:len(board)],
                 "片段庄位或公共牌冲突")
    opening = group.get("opening",{})
    if "dealt" in opening:
        _require({str(s) for s in opening["dealt"]}==roster.keys(),"参局座位冲突")
    for names in ("names","canonical"):
        for k,name in group.get("roster",{}).get(names,{}).items():
            _require(k in roster and _player(db,name)==roster[k]["player_id"],"历史与本次玩家身份冲突")
    for current,old in ((opening.get("stacks"),raw["stacks_before"]),
                        (group.get("stacks_before"),raw["stacks_before"]),
                        (group.get("balances_after"),raw["balances_at_next_boundary"])):
        if current is not None:
            _require(len(current)==9 and all(v is None or v==old[i] for i,v in enumerate(current)),
                     "起筹或收池余额冲突")
    seen = group.get("route",{}).get("actions")
    if seen is not None:
        expected = _actions(proof["actions"],"raw_amount")
        route = [(a["seat"],a["street"],a["kind"],a["amount"]) for a in seen]
        it = iter(expected)
        _require(route==expected if group.get("route_status")=="complete" else all(a in it for a in route),
                 "复读行动与历史牌谱冲突")
    for k in ("board","streets"):
        _require(group.get(k,hand[k])==hand[k],"牌面或行动路线冲突")
    receipt = group.get("receipt",{})
    shown = hand.get("nets") or {str(hand.get("winner")):hand.get("displayed_net",hand.get("net"))}
    _require(receipt.get("status")!="conflict" and all(v is None or shown.get(str(s))==v
             for s,v in enumerate(receipt.get("net") or [],1)),"收池净赢冲突")
    if "review" in group:
        new = group["review"]
        for key in ("button","blinds","ante","board","streets","pot","refund","payout","showdown",
                    "winner","net","payouts","nets","insurance_premium","insurance_seat",
                    "squid_credits","squid_debits","between_hands"):
            _require(new.get(key)==hand.get(key),"牌局规则、行动或结算不一致")
        _require(sorted(new.get("undealt",[]))==sorted(hand.get("undealt",[])),"未发牌席冲突")
        for k,cards in new.get("cards",{}).items():
            original = hand.get("cards",{}).get(k)
            _require(not original or set(cards)==set(original),"已亮手牌冲突")
    if "validation" in group:
        _require(_actions(group["validation"]["actions"])==_actions(proof["actions"]),
                 "候选行动增量与已入库手牌冲突")


def _same_source(db,video,state,group,index,spans):
    movie = Path(video).resolve()
    live = str(movie.parent/"audit141"/"source.json")
    receipt = group.get("receipt",{})
    wanted = (group["start"],max([group["end"],*receipt.get("frames",[]),
                                  *receipt.get("tail_frames",[])]))
    matches = []
    for row in db.execute(_HANDS+"(s.sha256=? OR s.locator IN (?,?)) ORDER BY h.id",
                          (state["video_sha256"],str(movie),live)):
        if row["locator"]==live:
            interval = dedup143.span(json.loads(row["raw_json"]))
            _require(interval and not dedup143.overlap(interval,wanted),"实时记录已覆盖或交叠，需核验实时账本")
            continue
        raw = _saved(row,state)
        interval = dedup143.span(raw)
        _require(interval,"同录像历史缺少可靠帧范围")
        parts = raw.get("parts",[])
        if not dedup143.overlap(interval,wanted):
            _require(not {p["evidence_sha256"] for p in parts}.intersection(group["digests"]),
                     "相同片段证据指向不同帧范围")
            continue
        _require(parts and spans==[p["main"] for p in parts],"同录像历史仅部分交叠，整手范围需复核")
        _compatible(db,row,raw,group,index)
        original = [p["evidence_sha256"] for p in parts]
        stable = group["digests"]==original
        if not stable:
            _require(all(d not in original or d==o for d,o in zip(group["digests"],original)),
                     "已有片段摘要对应的帧范围发生变化")
            _require(any(p.get("dealer") for p in index["parts"]),"片段变化且未能复核庄位")
        reason = "同录像、时间轴及原片段证据已核验" if stable else "重识别后主帧范围与历史证据一致"
        matches.append(dict(status="duplicate",history_id=row["id"],reason=reason))
    _require(len(matches)<=1,"多手历史同时覆盖当前整手")
    return matches[0] if matches else None


def _cross_source(db,state,group,index):
    hand = group.get("review")
    if not hand or not group.get("validation"):
        return None
    board = ",".join(hand["board"])
    actions = _actions(group["validation"]["actions"])
    names = group.get("roster",{}).get("names",{})
    players = {k:_player(db,v) for k,v in names.items()}
    matches = []
    for row in db.execute(_HANDS+"""s.sha256<>? AND h.sb=? AND h.bb=? AND h.mode=?
                         AND coalesce(h.board_raw,'')=? ORDER BY h.id""",
                         (state["video_sha256"],*hand["blinds"],group["mode"],board)):
        roster = _roster(db,row["id"])
        events = [x for x in _events(db,row["id"]) if x[2]!="refund"]
        same_route = actions==events and bool(actions)
        common = [s for s,pid in players.items() if pid and s in roster and roster[s]["player_id"]==pid]
        if not same_route and (len(common)<2 or row["button_seat"]!=hand["button"]):
            continue
        before = group["stacks_before"]
        known = [s for s in common if roster[s]["stack_start"] is not None]
        changed = [s for s in known if before[int(s)-1]!=roster[s]["stack_start"]]
        if not board and (not common or len(changed)>=2):
            # Unrelated walks and repeat folds are common without community cards.
            continue
        if not same_route:
            _require(len(common)!=len(players) or len(known)!=len(players) or changed,
                     "异源同牌桌同起筹，但行动增量冲突")
            continue
        _require(len(common)==len(roster)==len(players) and len(known)==len(players) and not changed,
                 "异源同路线，座位身份或起筹缺失、冲突")
        raw = json.loads(row["raw_json"])
        _require(store.digest(raw)==row["content_hash"] and raw.get("parts"),
                 "异源疑似重复，缺少完整历史证据")
        _compatible(db,row,raw,group,index)
        matches.append(row["id"])
    _require(len(matches)<=1,"多条历史与异源牌谱匹配")
    if matches:
        return dict(status="duplicate",history_id=matches[0],reason="异源座位、起筹、牌谱和结算均一致")


def lookup(db,video,state,group,index_group):
    """Return a blocking decision or None. Never write, commit or cache a DB snapshot."""
    try:
        spans = _evidence(group,index_group)
        same = _same_source(db,video,state,group,index_group,spans)
        return same or _cross_source(db,state,group,index_group)
    except (KeyError,IndexError,TypeError,ValueError,AttributeError) as exc:
        return dict(status="blocked",reason=f"历史覆盖核验未通过，{exc}")
