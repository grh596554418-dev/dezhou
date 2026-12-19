"""Cross-check the independent sealed-video decode against imported live ledgers."""
from contextlib import closing
import json
from pathlib import Path

from .. import batch115 as files
from ..audit import hash_file
from ..history import store,response_models
from .dedup143 import equivalent,overlap,span
from .receipt142 import identities,Pending


def configure(video,archive,history):
    path=Path(video).resolve().parent/"audit141"/"source.json"
    if not path.parent.exists():
        return None
    cfg=files.read(path)
    if (cfg["kind"]!="live_frame_stream" or cfg["video"]!=str(Path(video).resolve())
            or cfg["history"]!=str(Path(history).resolve())):
        raise ValueError("录像或正式库不属于逐手审核会话")
    archive.declared_standard142=cfg["game"]=="standard"
    return cfg


def contrary(obs):
    return any(f.confidence>=.78 and
               (k.startswith("squid.seat.") and f.value=="present" or
                k=="hand.squid_settlement_animation" and f.value is True or
                k=="squid.remaining" and type(f.value)==int and f.value>0)
               for k,f in obs.fields.items())


def same_recording(target,folder,h,raw,proof,interval,clock):
    # A fully observed ledger need not have the optional route repair proof93.
    left,right=raw.get("capture93") or {},proof.get("capture93") or {}
    if not left or not right or left.get("room") and right.get("room") and left["room"]!=right["room"]:
        return False
    origin=target.execute("""SELECT json_extract(details_json,'$.archive_hand') FROM audits
        WHERE hand_id=? AND code='verified_replay_auto_import' ORDER BY id LIMIT 1""",(h["id"],)).fetchone()
    if not origin or type(origin[0])!=int:
        return False
    try:
        ticket=files.read(folder/f"ready-{origin[0]:08}.json")
        start,end=interval
        return (ticket["id"]==origin[0] and ticket["source"]==h["sha256"]
                and end<len(clock) and [(r["index"],r["stamp"]) for r in ticket["frames"]]
                ==[(i,clock[i]) for i in range(start,end+1)])
    except (ValueError,OSError,KeyError,TypeError):
        return False


def reconcile(video,archive,history,ids,guard,cfg,opposite,clock):
    folder=Path(video).resolve().parent/"audit141"
    manifest=folder/"source.json"
    label=folder.parent.name
    sha=hash_file(manifest)
    output=folder/"reconciliation145.json"
    rows=[]
    allow=all(response_models.training_allowed(dict(source_sha256=h,source_label=label))
              for h in (sha,archive.sha256))
    if files.read(manifest)!=cfg or not Path(history).is_file():
        raise ValueError("逐手审核清单或正式库发生变化")
    with closing(store.connect(archive.db,read_only=True)) as source,store.transaction(history) as target:
        source.execute("BEGIN")
        final={}
        blocked={}
        for key in ids:
            h=source.execute("SELECT * FROM hands WHERE id=? AND review_status='verified'",(key,)).fetchone()
            origin=source.execute("SELECT * FROM sources WHERE id=?",(h["source_id"],)).fetchone()
            guard(source,h,origin)
            raw=json.loads(h["raw_json"])
            interval=span(raw)
            valid=bool(allow and interval and origin["sha256"]==archive.sha256 and
                       cfg["blinds"]==[h["sb"],h["bb"]] and cfg["game"]==h["mode"] and
                       (h["mode"]!="standard" or
                        raw.get("game_basis142")=="explicit_panel_standard" and
                        not any(interval[0]<=i<=interval[1] for i in opposite)))
            if not valid:
                blocked[key]="来源已留出或录像校验失败" if not allow else "来源、盲注或牌局模式与本桌不符"
            try:
                identities(source,target,h,origin)
            except Pending:
                blocked.setdefault(key,"座位身份未逐一绑定或一人重复入座")
                valid=False
            final[key]=(h,interval,valid,raw)
        live=list(target.execute("""SELECT h.*,s.sha256 FROM hands h JOIN sources s ON s.id=h.source_id
            WHERE s.locator=? AND s.adapter='verified_replay_auto' ORDER BY h.id""",(str(manifest),)))
        ranges=[span(json.loads(h["raw_json"])) for h in live]
        remaining=set(final)
        before=None
        for h,interval in zip(live,ranges):
            matches=[k for k,(_,other,_,_) in final.items() if overlap(interval,other)]
            remaining.difference_update(matches)
            k=matches[0] if len(matches)==1 else None
            raw=json.loads(h["raw_json"])
            status,reason="conflict","录像与实时的证据、身份、桌规或结算不一致"
            if not allow or h["sha256"]!=sha:
                reason="来源已留出或会话校验失败"
            elif not matches:
                status,reason="unmatched","录像未找到可独立核验的重叠手"
            elif k is not None:
                other,region,valid,proof=final[k]
                if (valid and h["review_status"]=="verified" and interval==region and sum(overlap(region,r) for r in ranges)==1
                        and same_recording(target,folder,h,raw,proof,interval,clock)
                        and equivalent(source,other,target,h)):
                    status,reason="confirmed","时间轴、牌桌、行动、身份和结算一致"
            if status!="confirmed" and h["review_status"]=="verified":
                if before is None:
                    before=response_models.snapshot(target)
                store.review_hand(target,h["id"],"pending","145 "+reason)
            rows.append(dict(live_id=h["id"],final_id=k,status=status,start=interval[0],
                             end=interval[1],reason=reason))
        if before is not None:
            response_models.refresh(target,before)
        approved=[]
        for k in sorted(remaining):
            h,region,valid,_=final[k]
            if valid:
                approved.append(k)
            rows.append(dict(live_id=None,final_id=k,status="final_only" if valid else "blocked",
                             start=region[0],end=region[1],reason="仅录像核验" if valid else "来源、身份或桌规未通过"))
        summary=dict(schema=145,video_sha256=archive.sha256,session_sha256=sha,rows=rows,
                     **{name:sum(r["status"]==status for r in rows)
                        for name,status in (("confirmed","confirmed"),("conflicts","conflict"),
                             ("unmatched","unmatched"),("final_only","final_only"),("blocked","blocked"))})
        if output.exists() and files.read(output)!=summary:
            raise ValueError("已固化对账与本次不同，请人工复核")
        if not output.exists():
            store.audit_event(target,"reconciliation145",{k:v for k,v in summary.items() if k!="rows"})
    from .import183 import commit
    result=commit(archive,history,approved,guard,bound=True)
    for key in remaining.intersection(blocked):
        result["decisions183"][key]=dict(status="blocked",reason=blocked[key])
    result["skipped"]+=len(final)-len(approved)
    if not output.exists():
        files.publish(output,summary)
    return dict(result,reconciliation145=dict(path=str(output),**{k:v for k,v in summary.items() if k!="rows"}))
