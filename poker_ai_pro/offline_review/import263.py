"""Import only regenerated, bound whole hands. Never load a saved whole report."""
from bisect import bisect_left, bisect_right
from contextlib import closing
import json
from pathlib import Path
from uuid import uuid4

from .. import batch115 as files
from ..audit import hash_file
from ..history import projection, response_models, store
from . import archive82, continuous176, coverage263, hands178, review182, roster262, settlement262, whole262


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _decision(status, reason, **extra):
    return dict(status=status,reason=reason,**extra)


def _result(notes, backup=None):
    inserted=sum(note["status"]=="inserted" for note in notes.values())
    return dict(inserted=inserted,skipped=len(notes)-inserted,decisions=notes,backup=backup)


def _report(video,state,descriptor,number,digest):
    data=whole262._report(video,state,descriptor,number)
    prefix,role={178:("hands178","review_index_only"),182:("review182","secondary_review_only")}[number]
    _check(files._digest(data)==digest and data["role"]==role and
           Path(descriptor["path"]).name==f"{prefix}-{digest[:16]}.json","复核清单内容或文件名不符")
    return data


def _bound(video,state,archive,history,descriptor,review,whole):
    """Join by original group number, never by a report's ordinal alone."""
    _check(video.is_file() and history.is_file() and not history.samefile(archive.db) and
           not video.samefile(history),"正式库与录像或回放库路径不符")
    _check(state.get("sealed") is True and state.get("version")==82 and
           whole["schema"]==262 and whole["role"]=="whole_review_only" and
           state["video_sha256"]==whole["video_sha256"]==archive.sha256 and
           state["frames_sha256"]==whole["frames_sha256"],"整手清单与录像不符")
    data=_report(video,state,descriptor,178,whole["index_sha256"])
    groups=data["hands"]
    _check(len(groups)==len(whole["groups"]) and
           sorted(hands178.fragments(archive),key=lambda r:r["start"])==
           [p for g in groups for p in g["parts"]],"录像片段遗漏或有变更")
    pairs=[]
    previous=-1
    for number,(index,g) in enumerate(zip(groups,whole["groups"]),1):
        parts=index["parts"]
        _check(parts and index["number"]==g["number"]==number and
               previous<index["start"]==g["start"]==parts[0]["start"] and
               g["end"]==index["end"]==parts[-1]["end"]<state["total"] and
               g["parts"]==[p["id"] for p in parts] and
               (index["status"]=="verified")== (g["status"]=="verified") and
               all(p["status"]==index["status"] for p in parts),"手牌范围或原始审核状态不符")
        previous=g["end"]
        if index["status"]!="verified":
            pairs.append((g,index))
    return pairs


def _source(video,state,history,review,whole):
    """Recheck sealed primary, secondary and target, also under the write lock."""
    archive82.verify_files(video,state)
    saved=json.loads(video.with_name("archive82.json").read_text(encoding="utf-8"))
    _check(all(saved[k]==state[k] for k in
               ("version","sealed","video_sha256","frames_sha256","total","first_ns","last_ns")),
           "录像封存状态已变更")
    secondary=_report(video,state,review,182,whole["secondary_sha256"])
    manifest=video.parent/"audit141"/"source.json"
    cfg=files.read(manifest)
    _check(cfg["kind"]=="live_frame_stream" and cfg["video"]==str(video) and
           cfg["history"]==str(history) and secondary.get("game") in (None,cfg["game"]) and
           cfg["game"] in ("standard","classic_squid") and cfg["blinds"] in ([2,4],[3,6]),
           "桌规、录像或目标库与审核清单不符")
    times=[t for t,_ in archive82.read_evidence(video,state)]
    observed={r["frame"]:r for r in secondary.get("landmarks",[])}
    _check(len(observed)==len(secondary.get("landmarks",[])) and secondary["total"]==len(times)
           and all(type(i) is int and 0<=i<len(times) and times[i]==r["capture_ns"]
                   for i,r in observed.items()),"复读帧时钟与封存主片不一致")
    hashes={"video.mp4":state["video_sha256"],"frames.jsonl":state["frames_sha256"],
            "audit141/source.json":hash_file(manifest)}
    stamps=[]
    if secondary.get("mode")=="continuous":
        seal=continuous176.verify(video,state)
        _check(seal and all(seal[k]==secondary[k] for k in ("movie_sha256","index_sha256","count")),
               "连续录像来源不符")
        hashes.update({"continuous176.mp4":seal["movie_sha256"],"continuous176.jsonl":seal["index_sha256"]})
        stamps=[t for t,*_ in continuous176.rows(video)]
    label=video.parent.name
    allow=all(response_models.training_allowed(dict(source_sha256=sha,source_label=label))
              for sha in hashes.values())
    return dict(config=cfg,times=times,hashes=hashes,allowed=allow,secondary=secondary,
                stamps=stamps,landmarks=observed)


def _receipts(source,index):
    groups=index["hands"]
    pending=[g for g in groups if g["status"]=="pending"]
    records=[review182._receipt(g,tail,source["landmarks"]) for g,tail in
             review182._tails(pending,source["times"],groups)]
    _check(records==source["secondary"].get("receipts",[]),"净赢与收池余额不符合复读原始帧")


def _identity(db,g):
    seats={str(s) for s in g["opening"]["dealt"]}
    roster=g["roster"]
    names,canonical=roster["names"],roster["canonical"]
    if (roster["status"]!="verified" or roster["missing"] or set(names)!=seats or
            set(canonical)!=seats or len(set(canonical.values()))!=len(seats)):
        return False
    for key,name in names.items():
        evidence=roster["evidence"][key]
        if (not roster262.usable(name) or not evidence.get("frames") or
                not all(g["start"]<=f<=g["end"] for f in evidence["frames"])):
            return False
        player=store.resolve(db,"wepoker",name,suggest=False)["player_id"]
        current=name
        if player is not None:
            current=db.execute("SELECT canonical_name FROM players WHERE id=? AND platform='wepoker'",
                               (player,)).fetchone()[0]
        if current!=canonical[key]:
            return False
    return True


def _reason(db,video,state,g,index,source,opposite):
    if not source["allowed"]:
        return "来源已留出"
    hand=g["review"]
    cfg=source["config"]
    if not source["secondary"].get("game"):
        return "二次复读未确认玩法，保留待审"
    start,end=g["start"],g["end"]
    if (index.get("mixed") or g["issues"] or g["identity_status"]!="verified" or
            g["settlement_status"]!="verified" or g["route_status"]!="complete"):
        return "行动、身份或结算未核实"
    if (hand["blinds"]!=cfg["blinds"] or g["mode"]!=cfg["game"] or
            (g["mode"]=="standard" and any(start<=i<=end for i in opposite))):
        return "盲注或玩法冲突"
    roster=g["roster"]
    if (roster["source"]!=state["video_sha256"] or roster["frames_sha256"]!=state["frames_sha256"]
            or (roster["start"],roster["end"])!=(start,end) or not _identity(db,g)):
        return "实测姓名未绑定到本手或玩家映射变更"
    frames=source["times"]
    if any(not 0<b-a<2_000_000_000 for a,b in zip(frames[start:end],frames[start+1:end+1])):
        return "手内时钟断源"
    if (hand["button"]!=index["parts"][0]["dealer"] or hand["board"]!=g["board"]
            or hand["streets"]!=g["streets"] or hand.get("cards") or
            set(range(1,10))-set(hand["undealt"])!=set(g["opening"]["dealt"])):
        return "庄位、实发席位、行动或牌面不符"
    return None


def _scan(db,video,state,pairs,source,opposite):
    notes={}
    for g,index in pairs:
        key=g["number"]
        match=coverage263.lookup(db,video,state,g,index)
        if match is not None:
            notes[key]=match
        elif g["status"]!="ready":
            notes[key]=_decision("pending",g["reason"])
        elif source is None:
            notes[key]=_decision("blocked","缺少可验证的桌规或二次复读")
        elif reason:=_reason(db,video,state,g,index,source,opposite):
            notes[key]=_decision("blocked",reason)
    return notes


def _backup(history,db):
    """BEGIN IMMEDIATE holds writer ownership. Snapshot through a separate reader."""
    folder=history.parent/"history_backups"
    folder.mkdir(exist_ok=True)
    path=folder/f"{history.stem}-before263-{uuid4().hex}.sqlite"
    path.touch(exist_ok=False)
    count=db.execute("SELECT count(*) FROM hands").fetchone()[0]
    with closing(store.connect(history,read_only=True)) as src,closing(store.connect(path)) as dst:
        src.backup(dst)
    with closing(store.connect(path,read_only=True)) as copied:
        _check(store.assert_history(copied)==store.SCHEMA_VERSION and
               copied.execute("PRAGMA integrity_check").fetchone()[0]=="ok" and
               copied.execute("PRAGMA foreign_key_check").fetchone() is None and
               copied.execute("SELECT count(*) FROM hands").fetchone()[0]==count,
               "写入前数据库备份回读失败")
    digest=hash_file(path)
    snapshot=folder/f"{history.stem}-before263-{digest}.sqlite"
    if snapshot.exists():
        _check(not snapshot.is_symlink() and hash_file(snapshot)==digest,"旧备份摘要不一致")
        path.unlink()
    else:
        path.rename(snapshot)
    _check(hash_file(snapshot)==digest,"备份文件摘要不符")
    return dict(path=str(snapshot),sha256=digest,hands=count)


def _proof(replay,state,g,index):
    parts=whole262._load(replay,state["video_sha256"],index,state)
    _check([p["content_hash"] for p in parts]==g["digests"] and
           all(p["raw"]["table"][1]==g["review"]["button"] for p in parts),
           "回放证据或庄位已变更")
    for p,part in zip(index["parts"],parts):
        raw=part["raw"]
        origin=replay.execute("""SELECT s.locator FROM hands h JOIN sources s ON s.id=h.source_id
            WHERE h.id=? AND h.review_status='pending' AND h.legacy_source='offline_replay'
            AND s.platform='wepoker' AND s.sha256=?""",(p["id"],state["video_sha256"])).fetchone()
        _check(origin and origin["locator"]==raw["video"] and raw["table"][0]==raw["capture93"]["key"]
               and all(p["start"]<=r["frame"]<=p["end"] for r in raw["observations"]),
               "片段来源或原始观察帧范围冲突")
    if g["mode"]=="standard":
        _check(not any(p["raw"].get("classic_squid") for p in parts),"普通局出现鱿鱼证据")
    checked=settlement262.validate(g["review"],g["stacks_before"],g["balances_after"])
    _check(json.loads(json.dumps(checked))==g["validation"],"独立逐座对账与候选不一致")
    checked["capture"]=[p["raw"]["capture93"] for p in parts]
    actions=checked["actions"]
    observed=g["route"]["actions"]
    _check(len(actions)==len(observed),"原始动作与记账条数不符")
    for event,proof in zip(actions,observed):
        _check((event["player"],event["street"],event["kind"],event["raw_amount"])==
               (proof["seat"],proof["street"],proof["kind"],proof["amount"]) and
               any(p["start"]<=proof["frame"]<=p["end"] for p in index["parts"]),
               "动作来源、金额或帧范围不符")
        event.update(recorded_frame_candidates=[proof["frame"]],evidence263=proof)
    return checked


def _insert(db,video,state,g,index,source,checked,whole):
    hand=g["review"]
    start,end=g["start"],g["end"]
    names=g["roster"]["names"]
    players={s:store.ensure_player(db,"wepoker",name) for s,name in names.items()}
    _check(len(set(players.values()))==len(names),"同一玩家重复入座")
    actions=checked["actions"]
    opportunities,exclusion=projection.opportunities({int(k) for k in names},actions,*hand["blinds"])
    sha=state["video_sha256"]
    db.execute("""INSERT INTO sources(locator,sha256,adapter,platform,imported_utc)
               VALUES(?,?,'verified_replay_auto','wepoker',?) ON CONFLICT DO NOTHING""",
               (str(video),sha,store.utc_now()))
    origin=db.execute("""SELECT id FROM sources WHERE locator=? AND sha256=?
                      AND platform='wepoker' AND adapter='verified_replay_auto'""",(str(video),sha)).fetchone()
    _check(origin,"录像来源与历史库冲突")
    source_id=origin[0]
    parts=[dict(fragment=p["id"],group=g["number"],main=[p["start"],p["end"]],
                evidence_sha256=digest,reasons=p["reasons"]) for p,digest in zip(index["parts"],g["digests"])]
    times=source["times"]
    stamps=source["stamps"]
    for item,cap in zip(parts,checked["capture"]):
        a,b=item["main"]
        item.update(capture_key=cap["key"],start_ns=times[a],end_ns=times[b])
        if stamps:
            left,right=bisect_left(stamps,times[a]),bisect_right(stamps,times[b])-1
            item["continuous"]=[left,right] if left<=right else None
    room=next((cap["room"] for cap in checked["capture"] if cap.get("room")),None)
    evidence=sorted({start,end,*[e["frame"] for e in g["route"]["actions"]],
                     *g.get("finish266",{}).get("frames",[]),
                     *g["receipt"].get("frames",[]),*g["receipt"].get("tail_frames",[]),
                     *g["next_boundary"].get("frames",[]),*g.get("previous264",{}).get("frames",[])})
    key=f"whole263:{sha}:{start}-{end}"
    raw=dict(start=start,end_frame=end,start_ns=times[start],end_ns=times[end],
             video=str(video),sha256=sha,frames_sha256=state["frames_sha256"],hashes=source["hashes"],
             review_basis="verified_whole263",review=hand,parts=parts,actions=actions,
             refunds=checked["refunds"],evidence_frames=evidence,
             observed_names=names,player_ids=players,stacks_before=g["stacks_before"],
             balances_at_next_boundary=g["balances_after"],opportunity_exclusion=exclusion,
             index_sha256=whole["index_sha256"],secondary_sha256=whole["secondary_sha256"],
             evidence263=g)
    digest=store.digest(raw)
    hid=db.execute("""INSERT INTO hands(source_id,external_key,content_hash,table_key,legacy_source,
        timestamp_raw,timestamp_basis,sb,bb,mode,button_seat,board_raw,raw_json,dedup_key,
        settlement_json,review_status) VALUES(?,?,?,?,'reviewed_replay',?,'video_offset',
        ?,?,?,?,?,?,?,?,'verified')""",(source_id,key,digest,room,f"frame:{start}",*hand["blinds"],
        g["mode"],hand["button"],",".join(hand["board"]),store.json_text(raw),
        store.digest([sha,start,end]),store.json_text(hand))).lastrowid
    for s,name in names.items():
        seat=int(s)
        db.execute("""INSERT INTO roster(hand_id,ordinal,player_id,observed_name,seat,dealt,stack_start)
                    VALUES(?,?,?,?,?,1,?)""",(hid,seat,players[s],name,seat,g["stacks_before"][seat-1]))
    refunds=[dict(street=actions[-1]["street"],player=s,amount=n,kind="refund",raw_amount=n,
                  semantics="incremental",provenance="inferred",basis="unmatched_wager_and_payout")
             for s,n in checked["refunds"]]
    for seq,e in enumerate(actions+refunds,1):
        db.execute("""INSERT INTO events(hand_id,seq,roster_ordinal,street,kind,amount,raw_amount,
                    amount_semantics,raw_json,provenance) VALUES(?,?,?,?,?,?,?,?,?,?)""",
                   (hid,seq,e["player"],e["street"],e["kind"],e["amount"],store.json_text(e["raw_amount"]),
                    e["semantics"],store.json_text(e),e["provenance"]))
    projection.store_opportunities(db,hid,opportunities)
    store.audit_event(db,"verified_replay_auto_import",
                      dict(archive_hand=g["parts"][0],source_sha256=sha,whole263=g["number"],
                           fragments=g["parts"],content_hash=digest),
                      hand_id=hid,source_id=source_id,external_key=key)
    _check(db.execute("SELECT count(*) FROM events WHERE hand_id=?",(hid,)).fetchone()[0]==
           len(actions)+len(refunds) and
           store.digest(json.loads(db.execute("SELECT raw_json FROM hands WHERE id=?",(hid,)).fetchone()[0]))==digest,
           "新增记录回读不一致")
    return hid


def commit(video,state,archive,history,report178,review,whole,*,opposite=()):
    """Two-pass import. Any unexpected change or insert failure rolls back the batch."""
    video,history=Path(video).resolve(),Path(history).resolve()
    opposite=set(opposite)
    pairs=_bound(video,state,archive,history,report178,review,whole)
    if not pairs:
        return _result({})
    possible=(any(g["status"]=="ready" for g,_ in pairs)
              and (video.parent/"audit141"/"source.json").is_file()
              and review.get("status")=="completed" and review.get("path"))
    source=_source(video,state,history,review,whole) if possible else None
    with closing(store.connect(history,read_only=True)) as db:
        _check(store.assert_history(db)==store.SCHEMA_VERSION,"正式库版本不符")
        db.execute("BEGIN")
        notes=_scan(db,video,state,pairs,source,opposite)
    if len(notes)==len(pairs):
        return _result(notes)
    # A supplied or persisted report cannot authorize an insert. Re-read the actual
    # evidence including name crops, without holding a write lock during OCR.
    fresh=whole262.build(video,state,archive,history,report178,review)
    _check(store.digest(fresh)==store.digest(whole),"候选与重新核对的录像证据不一致")
    with closing(store.connect(archive.db,read_only=True)) as replay,store.transaction(history) as db:
        replay.execute("BEGIN")
        pairs=_bound(video,state,archive,history,report178,review,fresh)
        current=_source(video,state,history,review,fresh)
        _check(current["hashes"]==source["hashes"],"写入前录像或桌规变更")
        index_data=files.read(report178["path"])
        _check(files._digest(index_data)==fresh["index_sha256"],"写入前整手索引已变更")
        _receipts(current,index_data)
        # Retain both initial and lock-time vetoes. A disappearing duplicate
        # cannot turn a previously rejected candidate into an approved one.
        notes.update(_scan(db,video,state,pairs,current,opposite))
        approved=[(g,index,_proof(replay,state,g,index)) for g,index in pairs if g["number"] not in notes]
        if not approved:
            return _result(notes)
        for g,_,_ in approved:
            prev=g.get("previous264")
            if prev:
                _check(g["number"]>1,"开局证据缺少相邻前手")
                prior=index_data["hands"][g["number"]-2]
                linked=whole262._load(replay,state["video_sha256"],prior,state)
                _check(prev["number"]==prior["number"] and
                       [p["content_hash"] for p in linked]==prev["digests"],"前手结算证据已变更")
            nxt=g.get("next_boundary")
            if nxt:
                next_index=index_data["hands"][g["number"]]
                linked=whole262._load(replay,state["video_sha256"],next_index,state)
                _check(nxt["number"]==next_index["number"] and
                       [p["content_hash"] for p in linked]==nxt["digests"],"下一手开局证据已变更")
        backup=_backup(history,db)
        before=None
        if (*current["config"]["blinds"],current["config"]["game"])==response_models.GAME:
            before=response_models.snapshot(db)
        for g,index,checked in approved:
            match=coverage263.lookup(db,video,state,g,index)
            if match is not None:
                notes[g["number"]]=match
                continue
            hid=_insert(db,video,state,g,index,current,checked,fresh)
            notes[g["number"]]=_decision("inserted","整手证据与九席余额复核通过",history_id=hid)
        if before is not None:
            response_models.refresh(db,before)
        result=_result(notes,backup)
        _check(db.execute("SELECT count(*) FROM hands").fetchone()[0]==backup["hands"]+result["inserted"],
               "新旧手牌计数不一致")
    return result

