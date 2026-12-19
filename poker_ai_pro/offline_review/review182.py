"""Independent review of uncertain windows, always separate from primary IDs."""
import argparse
from bisect import bisect_right
from contextlib import closing
from dataclasses import replace
import json
from pathlib import Path
import shutil
import sqlite3
from uuid import uuid4

import cv2

from .. import batch115 as files
from ..audit import hash_file
from ..calibration import H5_831, H5_ENCODED_SIZE
from ..history.store import connect
from ..replay_archive import ReplayArchive
from ..replay_cues import ReplayVision
from ..state import StateTracker
from . import archive82, archive159, continuous176, hands178, reconcile145, reviewqueue261
from .capture_scope93 import CaptureScope
from .caption262 import CaptionReader
from .identities import SeatIdentity


def _frames(path, indexes):
    """Dense transport slots only. Restore actual video indexes before review."""
    cap=cv2.VideoCapture(str(path))
    cursor=0
    try:
        for local,index in enumerate(indexes):
            if index<cursor:
                raise ValueError("二次复核帧序异常")
            if index-cursor>24:
                if not cap.set(cv2.CAP_PROP_POS_FRAMES,index) or cap.get(cv2.CAP_PROP_POS_FRAMES)!=index:
                    raise ValueError("复核定位失败")
                cursor=index
            while cursor<index:
                if not cap.grab():
                    raise ValueError("无法跳至待审帧")
                cursor+=1
            ok,frame=cap.read()
            if (not ok or frame.shape!=(*H5_ENCODED_SIZE[::-1],3) or
                    cap.get(cv2.CAP_PROP_POS_FRAMES)!=index+1):
                raise ValueError("复核解码与帧号不符")
            cursor+=1
            # archive159 uses this dense offset only as a transport check.
            # All elapsed times come from the original capture_ns below.
            yield local,local*500_000_000,archive159.BGRFrame(frame),None,None
    finally:
        cap.release()


def _decode(path,indexes,times,workers):
    reader=ReplayVision(H5_831,None,None,(0,0,*H5_ENCODED_SIZE),read_table_id=True)
    frames=_frames(path,indexes)
    evidence=((times[i],None) for i in indexes)
    with closing(frames),closing(archive159.observations(frames,evidence,reader,path,
                 len(indexes),workers,{},with_canvas=True)) as stream:
        for local,frame,_,obs,canvas in stream:
            index=indexes[local]
            yield index,frame,replace(obs,frame_id=f"live:{index}"),canvas


def _landmarks(groups,total):
    """Re-read start/end, receipt and first failed proof, even on legacy files."""
    indices=set()
    for group in groups:
        for p in group["parts"]:
            failure=(p.get("failure") or {}).get("frame")
            for i in (p["start"],p["end"],failure,*p["terminal"]):
                if i is not None:
                    indices.update(range(max(0,i-1),min(total,i+2)))
    return sorted(indices)


def _tails(groups,times,all_groups):
    # Bound by capture time and the next hand, not by a fixed nine frames.
    starts=sorted(g["start"] for g in all_groups)
    for group in groups:
        part=group["parts"][-1]
        first=min(part["terminal"],default=part["end"]+1)
        next_hand=bisect_right(starts,group["start"])
        stop=starts[next_hand] if next_hand<len(starts) else len(times)
        tail=[]
        for i in range(first,min(stop,first+120)):
            if (times[i]-times[first]>10_000_000_000 or
                    (i and not 0<times[i]-times[i-1]<2_000_000_000)):
                break
            tail.append(i)
        yield group,tail


def _blind_reset(row):
    bets=row.get("contributions") or ()
    if len(bets)!=9 or not all(type(x) is int and x>=0 for x in bets):
        return False
    posted=sorted(v for v in bets if v)
    return (posted in ([2,4],[3,6]) and not any(row["board"]) and
            row.get("pot") in {sum(posted)+n*posted[0] for n in range(2,10)})


def _receipt(group,tail,by_frame):
    """Collect one caption span. Visible balances are not proof of a payout."""
    frames=[]
    part=group["parts"][-1]
    dealer=part.get("dealer")
    board=(part.get("board") or "").split(",")
    board=(board+[None]*5)[:5]
    room=layout=None
    started=ended=conflict=False
    amounts=[None]*9
    net_frames={}
    stable=[None]*9
    stack_frames={}
    last={}
    previous=None
    accepted=[]
    probes={}
    for i in tail:
        row=by_frame.get(i)
        if (not row or not dealer or row["status"]=="lobby" or row.get("room_change")
                or row.get("caption_stop262")
                or row.get("squid_animation") or row.get("transfers")
                or (row["dealer"] and row["dealer"]!=dealer)
                or (row.get("room") and room and row["room"]!=room)
                or (row.get("layout") and layout and row["layout"]!=layout)
                or (row["hero"] and group.get("pair") and set(row["hero"])!=set(group["pair"]))
                or _blind_reset(row) or (previous is not None and i!=previous+1)):
            break
        previous=i
        room=room or row.get("room")
        layout=layout or row.get("layout")
        if any(a and b and a!=b for a,b in zip(board,row["board"])):
            break
        board=[a or b for a,b in zip(board,row["board"])]
        probe=row.get("caption_probe262") or {}
        kind=probe.get("kind")
        if probe:
            if (ended or probe["dealer"]!=dealer or probe["room_min"]<.98 or
                    (probe["anchor"] not in accepted and
                     not (kind=="digits" and probe["anchor"]==i and row["banner"] is True))):
                break
            probes[str(i)]=kind
            if kind=="transition":
                continue
            if (probe["score"]<.88
                    or not ((kind=="masked" and row["status"]=="layout_mismatch")
                            or (kind=="digits" and row["status"]=="ok" and row["banner"] is True))):
                break
            if probe.get("conflict"):
                conflict=True
        masked=(kind=="masked" and row["status"]=="layout_mismatch")
        if not masked and (row["status"]!="ok" or row["dealer"]!=dealer):
            if started:
                break
            # A popup can end a raw fragment several frames before its banner.
            continue
        if row["banner"] is True or masked:
            if ended:
                break
            started=True
        elif started:
            ended=True
        else:
            continue
        accepted.append(i)
        net=probe["net"] if probe else row["net"] if row["banner"] is True else None
        if net and len(net)==9 and any(x is not None for x in net):
            frames.append(i)
            for seat,value in enumerate(net):
                if value is None:
                    continue
                if type(value) is not int or amounts[seat] not in (None,value):
                    conflict=True
                amounts[seat]=value
                net_frames.setdefault(str(seat+1),[]).append(i)
        stacks=None if masked else row.get("stack_candidates")
        if stacks and len(stacks)==9:
            for seat,value in enumerate(stacks):
                if type(value) is not int or value<0:
                    continue
                key=str(seat+1)
                if last.get(seat)==(i-1,value):
                    stable[seat]=value
                    stack_frames[key]=[i-1,i]
                elif stable[seat]!=value:
                    stable[seat]=None
                    stack_frames.pop(key,None)
                last[seat]=(i,value)
    # A split can appear in successive seat animations. Repetition must be
    # established separately for every visible amount.
    status=("conflict" if conflict else "repeated" if frames and all(len(v)>1 for v in net_frames.values())
            else "single" if frames else "unread")
    return dict(number=group["number"],status=status,frames=frames,net_frames=net_frames,
                net=amounts if frames and not conflict else None,tail_frames=accepted,
                caption_probes=probes,
                stable_stacks=stable if not conflict else [None]*9,
                stack_frames=stack_frames if not conflict else {},
                balance_basis="visible_only_requires_reconciliation")


def _evidence(i,obs):
    """Per-frame observations only. Never infer an action or player identity."""
    frame=hands178.read(obs)
    def val(key):
        f=obs.fields.get(key)
        if f and "conflict" not in (f.reason or ""):
            return ReplayArchive.value(obs,key)
    def seats(key):
        return [val(f"seat.{j}.{key}") for j in range(1,10)]
    return dict(frame=i,capture_ns=obs.capture_ns,status=obs.status,
                dealer=frame.dealer,hero=frame.cards,pot=frame.pot,collected=frame.collected,
                board=[val("board."+str(j)) for j in range(1,6)],
                banner=val("hand.settlement_banner"),net=val("hand.winner_nets"),
                room=frame.room,layout=frame.layout,boundary=frame.boundary,
                room_change=val("identity.room_change"),squid_animation=val("hand.squid_settlement_animation"),
                action_labels=val("hand.action_labels"),contributions=seats("bet"),
                stack_candidates=seats("stack_candidate"),not_dealt=seats("not_dealt"),
                transfers=val("hand.external_transfers"),showdown=val("hand.showdown_seats"))


def _primary(video,data,groups,times,workers,all_groups):
    from . import balance264
    tails=list(_tails(groups,times,all_groups))
    indices=set(_landmarks(groups,len(times)))
    boundaries={i for window in balance264.windows(all_groups,groups) for i in window}
    indices.update(boundaries)
    for _,tail in tails:
        indices.update(tail)
    indices=sorted(indices)
    if not indices:
        return
    limit=max(128,len(times)//8)
    if len(indices)>limit:
        data["primary_deferred"]=len(indices)-limit
        all_indices=set(indices)
        # Preserve consecutive frames for delayed banners and stable balances.
        # Round robin prevents an unusually long tail from starving later hands.
        selected={}
        for offset in range(max((len(t) for _,t in tails),default=0)):
            selected.update(dict.fromkeys(t[offset] for _,t in tails if offset<len(t)))
            if len(selected)>=limit:
                break
        selected.update(dict.fromkeys(indices))
        indices=sorted(list(selected)[:limit])
        data["remaining_primary"]=reviewqueue261.ranges(sorted(all_indices-set(indices)))
    starts={tail[0] for _,tail in tails if tail}
    caption=CaptionReader()
    with closing(_decode(video,indices,times,workers)) as stream:
        for i,frame,obs,canvas in stream:
            row=_evidence(i,obs)
            if i in starts:
                caption=CaptionReader()
            caption.inspect(row,frame,canvas)
            if i in boundaries:
                balance264.probe(row,frame,canvas)
            data["landmarks"].append(row)
    by_frame={r["frame"]:r for r in data["landmarks"]}
    data["receipts"]=[_receipt(g,tail,by_frame) for g,tail in tails]
    data["scanned"]+=len(indices)


def windows(groups,times,clocks,budget):
    """Compatibility interface for review-only intervals and outstanding hands."""
    plan=reviewqueue261.plan(groups,times,clocks,budget)
    return plan["windows"],plan["deferred"]


def _aux(video,state,history,data,groups,times,seal,workers):
    source=video.with_name(continuous176.MOVIE)
    clocks=list(continuous176.rows(video))
    budget=max(1200,len(times)//5)
    plan=reviewqueue261.plan(groups,times,clocks,budget)
    selected=plan["windows"]
    data.update(plan,mode="continuous",budget=budget,auxiliary_rows=[],
                **{k:seal[k] for k in ("movie_sha256","index_sha256","count")})
    if not selected:
        return
    indexes=[i for a,b in selected for i in range(a,b+1)]
    stamps=[t[0] for t in clocks]
    target=set(stamps[i] for i in indexes)
    shared={ns:(i,rows) for i,(ns,rows) in enumerate(archive82.read_evidence(video,state)) if ns in target}
    data["mapping"]=[[i,shared[stamps[i]][0]] for i in indexes if stamps[i] in shared]
    scratch=video.with_name("review182-"+uuid4().hex+".sqlite")
    archive=ReplayArchive(scratch,source,identity_db=history)
    cfg=reconcile145.configure(video,archive,history)
    data.update(scratch=scratch.name,game=cfg["game"] if cfg else None)
    if archive.sha256!=seal["movie_sha256"]:
        raise ValueError("辅助录像来源不符")
    scope=CaptureScope(archive,dict(frames_sha256=seal["index_sha256"]),StateTracker)
    blank=(SeatIdentity(),)*9
    opposite=set()
    starts={a for a,b in selected}
    with closing(_decode(source,indexes,stamps,workers)) as stream:
        for i,frame,obs,canvas in stream:
            if (i in starts and scope.clock) or i!=len(scope.clock):
                scope._close("review_window")
                scope.clock.extend([None]*(i-len(scope.clock)))
            data["auxiliary_rows"].append(_evidence(i,obs))
            ids=blank
            if stamps[i] in shared:
                ids=tuple(SeatIdentity(**x) for x in shared[stamps[i]][1])
            if cfg and cfg["game"]=="standard" and reconcile145.contrary(obs):
                opposite.add(i)
            scope.capture(i,frame,obs,ids,canonical=canvas)
    scope.finish()
    data["scanned"]+=len(indexes)
    ids=archive82.verified_ids(archive,len(stamps))
    data["parts"]=list(hands178.fragments(archive))
    with closing(connect(scratch,read_only=True)) as db:
        for key in ids:
            hand=db.execute("SELECT * FROM hands WHERE id=?",(key,)).fetchone()
            origin=db.execute("SELECT * FROM sources WHERE id=?",(hand["source_id"],)).fetchone()
            scope.check(db,hand,origin)
            raw=json.loads(hand["raw_json"])
            stop=max(raw["evidence_frames"])
            if (cfg and cfg["blinds"]==[hand["sb"],hand["bb"]] and cfg["game"]==hand["mode"]
                    and not any(raw["start"]<=n<=stop for n in opposite)):
                data["verified"].append(key)
    if continuous176.verify(video,state)!=seal:
        raise ValueError("辅助录像在复核期间变化")
    data["scratch_sha256"]=hash_file(scratch)


def run(video,state,history,index,*,workers=None):
    """Post-import evidence only. No secondary write to the primary tables."""
    try:
        data=dict(schema=182,rule=reviewqueue261.RULE,mode="primary_only",parts=[],verified=[],windows=[],scanned=0,
                  landmarks=[],role="secondary_review_only",
                  **{k:state[k] for k in ("video_sha256","frames_sha256","total")})
        report=files.read(index["path"])
        if any(report[k]!=state[k] for k in ("video_sha256","frames_sha256")):
            raise ValueError("复核来源与手牌索引不一致")
        pending=[g for g in report["hands"] if g["status"]=="pending"]
        if not pending:
            return dict(status="not_needed",verified=0,scanned=0)
        times=[ns for ns,_ in archive82.read_evidence(video,state)]
        _primary(video,data,pending,times,workers,report["hands"])
        seal=continuous176.verify(video,state)
        if seal:
            _aux(video,state,history,data,pending,times,seal,workers)
        archive82.verify_files(video,state)
        output=video.with_name("review182-"+files._digest(data)[:16]+".json")
        if not output.exists():
            files.publish(output,data)
        if files._digest(files.read(output))!=files._digest(data):
            raise ValueError("二次复核清单回读失败")
        queued=sum(b-a+1 for a,b in data.get("remaining",[]))+data.get("primary_deferred",0)
        return dict(status="completed",path=str(output),scanned=data["scanned"],queued=queued,
                    mode=data["mode"],verified=len(data["verified"]),
                    deferred=len(data.get("deferred",[])))
    except Exception as exc:
        # The independent primary archive transaction may already have committed.
        return dict(status="failed",error=f"{type(exc).__name__}: {exc}",scanned=0,verified=0)


def resume(video,report,*,budget=128):
    """Resume one immutable review page without opening the archive or history."""
    return reviewqueue261.resume(video,report,_decode,_evidence,budget=budget)


def recheck(video,output,history,*,workers=None):
    """Rebuild from original files in a fresh workspace. Discard cached results."""
    from .live_recording import archive_recording
    video,output,history=(Path(x).resolve() for x in (video,output,history))
    if video.parent in output.parents or output.exists():
        raise ValueError("请指定原场次以外的新目录")
    state=json.loads(archive82.state_path(video).read_bytes())
    archive82.verify_files(video,state)
    output.mkdir(parents=True,exist_ok=False)
    dest=output/video.parent.name
    dest.mkdir()
    copied=dest/video.name
    db=output/"history.sqlite"
    with closing(sqlite3.connect(history.as_uri()+"?mode=ro",uri=True)) as src,closing(sqlite3.connect(db)) as target:
        src.backup(target)
    for name in (video.name,"frames.jsonl","round157.jsonl",continuous176.SEAL,continuous176.MOVIE,continuous176.INDEX):
        src=video.with_name(name)
        if src.exists():
            shutil.copyfile(src,dest/name)
    original=video.parent/"audit141"/"source.json"
    if original.exists():
        cfg=files.read(original)
        if (Path(cfg["video"]).resolve()!=video or Path(cfg["history"]).resolve()!=history):
            raise ValueError("源清单路径与原始录像或历史库不符")
        (dest/"audit141").mkdir()
        files.publish(dest/"audit141"/"source.json",dict(cfg,video=str(copied),history=str(db)))
    sealed={k:state[k] for k in ("version","sealed","first_ns","last_ns","total","video_sha256","frames_sha256")}
    archive82.save(copied,dict(sealed,isolated185=True,stage="sealed",attempt=0,processed=0,error=None))
    result=archive_recording(copied,output/"replay.sqlite",db,output/"pending.sqlite",workers=workers)
    latest=json.loads(archive82.state_path(copied).read_bytes())
    if result.get("reused") or latest["processed"]!=state["total"] or latest["stage"]!="completed":
        raise ValueError("未完成独立重查")
    archive82.verify_files(video,state)
    files.publish(output/"recheck182.json",dict(source=str(video),history=str(history),
                  primary=sealed,isolated=True,result=result))
    return result


def main():
    p=argparse.ArgumentParser(description="在新目录独立重查，结果不写回原录像或正式库")
    p.add_argument("video",type=Path)
    p.add_argument("output",type=Path,help="隔离输出目录，续读时改传首次复读报告路径")
    p.add_argument("--history",type=Path)
    p.add_argument("--workers",type=int,choices=range(1,11))
    p.add_argument("--resume",action="store_true",help="按原时间轴单进程续读一页，不写入手牌库")
    p.add_argument("--budget",type=int,default=128,help="续读页帧数，1 至 512")
    args=p.parse_args()
    if args.resume:
        import sys
        if sys.platform=="win32":
            import ctypes
            kernel=ctypes.windll.kernel32
            kernel.SetPriorityClass(kernel.GetCurrentProcess(),0x40)
        cv2.setNumThreads(1)
        page=resume(args.video,args.output,budget=args.budget)
        print(f"只读核对 {page['scanned']} 帧，尚余 {page['remaining']} 帧。")
        if page.get("path"):
            print("本页证据",page["path"])
        return
    if not args.history:
        p.error("独立重查需要 --history")
    result=recheck(args.video,args.output,args.history,workers=args.workers)
    print("仅隔离副本",hands178.summary(result["hands178"]))
    print("复查清单",args.output/"recheck182.json")
    print("二次复核",result["review182"])
    report=result.get("session185")
    if report:
        print(report["summary"])
        if report.get("path"):
            print("中文逐手报告",report["path"])
    if result["review182"]["status"]=="failed":
        raise SystemExit(1)


if __name__=="__main__":
    main()
