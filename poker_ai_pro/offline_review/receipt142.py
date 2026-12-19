"""Seal one reviewed hand, then recheck it in the same transaction as import."""
from contextlib import closing
import json
from types import SimpleNamespace

from .. import batch115 as files
from ..audit import hash_file
from ..history import replay_import,store
from . import archive82
from .capture_scope93 import CaptureScope


class Pending(ValueError):
    """Evidence is insufficient for automatic import, keep the original recording."""


def fingerprint(db,hand):
    content=[]
    for table,order in (("hands","id"),("roster","ordinal"),("events","seq"),
                        ("preflop_opportunities","roster_ordinal"),("opponent_reveals","roster_ordinal")):
        key="id" if table=="hands" else "hand_id"
        rows=db.execute(f"SELECT * FROM {table} WHERE {key}=? ORDER BY {order}",(hand,))
        content.append([dict(r) for r in rows])
    return files._digest(content)


def seal(audit,event):
    archive=audit.archive
    key=event["id"]
    with closing(store.connect(archive.db,read_only=True)) as db:
        db.execute("BEGIN")
        row=db.execute("SELECT * FROM hands WHERE id=?",(key,)).fetchone()
        raw=json.loads(row["raw_json"])
        receipt=raw["receipt_frames"]
        start,end=raw["start"],receipt[-1]
        proof=[frame for frame in audit.frames if start<=frame["index"]<=end]
        if ([f["index"] for f in proof]!=list(range(start,end+1)) or
                any(f["blocked"] for f in proof)):
            raise Pending("逐手证据不连续或超出缓存")
        if [row["sb"],row["bb"]]!=audit.blinds or row["mode"]!=audit.game:
            raise Pending("桌规或盲注与录制配置不符")
        if audit.game=="standard" and (raw.get("game_basis142")!="explicit_panel_standard"
                                      or any(f["opposite"] for f in proof)):
            raise Pending("普通局声明与画面冲突")
        if audit.game=="classic_squid" and not raw.get("classic_squid"):
            raise Pending("没有实读持鱼证据")
        position=next((s for s in reversed(audit.scope.segments) if s["start"]<=start),None)
        if position is None:
            raise Pending("缺少连续牌桌区段")
        segment=dict(position)
        segment.setdefault("stop",len(audit.scope.clock))
        ticket=dict(schema=142,id=key,source=archive.sha256,total=len(audit.scope.clock),
                    frames=proof,segment=segment,digest=fingerprint(db,key))
    path=audit.folder/f"ready-{key:08}.json"
    files.publish(path,ticket)
    return path


def _new_name_verified(raw,source_hash,seat,name):
    """Only a contemporaneous correction or repeated, sealed native readings qualify."""
    from .roster262 import _automatic, usable
    if not usable(name) or not raw.get("terminal_frames") or raw.get("sha256")!=source_hash:
        return False
    key = str(seat)
    start,stop = raw["start"],raw["terminal_frames"][0]
    manual = raw.get("manual160",{}).get(key,{})
    if manual:
        return (name==manual.get("name") and type(manual.get("frame")) is int
                and start<=manual["frame"]<stop and manual["frame"] in raw["evidence_frames"])
    roster=raw.get("roster262",{})
    if (roster.get("status")!="verified" or roster.get("source")!=source_hash
            or not roster.get("frames_sha256")
            or roster["frames_sha256"]!=raw.get("capture93",{}).get("frames_sha256")
            or roster.get("start")!=start or roster.get("end")!=stop-1
            or roster.get("names",{}).get(key)!=name or roster.get("canonical",{}).get(key)!=name):
        return False
    note=roster.get("evidence",{}).get(key,{})
    frames=note.get("frames",[])
    if any(type(i) is not int or not start<=i<stop or i not in raw["evidence_frames"] for i in frames):
        return False
    if note.get("basis")=="manual":
        return len(frames)==1 and note.get("manual")=={name:frames[0]}
    if note.get("basis")!="native_repeated" or len(set(frames))<2 or not _automatic(name):
        return False
    scores=note.get("ocr",{}).get(name,{})
    for i in frames:
        evidence=scores.get(str(i))
        if not evidence or len(evidence)!=3:
            return False
        low,mean,glyph=evidence
        if not (low>=70 and mean>=73 or glyph is True):
            return False
    return True


def identities(source,target,hand,origin):
    raw=json.loads(hand["raw_json"])
    seen=set()
    for r in source.execute("SELECT seat,observed_name FROM roster WHERE hand_id=?",(hand["id"],)):
        name=r["observed_name"]
        actor=store.resolve(target,"wepoker",name,suggest=False)["player_id"]
        if actor is None:
            if not _new_name_verified(raw,origin["sha256"],r["seat"],name):
                raise Pending("身份未核实，暂缓写库")
            actor=("new",name)
        if actor in seen:
            raise Pending("身份绑定重复，暂缓写库")
        seen.add(actor)
    return False


def commit(folder,path,history):
    ticket=files.read(path)
    source=folder/"source.json"
    config=files.read(source)
    key=ticket["id"]
    if (ticket["schema"]!=142 or path!=folder/f"ready-{key:08}.json"
            or config["kind"]!="live_frame_stream" or config["history"]!=str(history.resolve())
            or hash_file(source)!=ticket["source"] or config["video"]!=str(folder.parent/"video.mp4")):
        raise ValueError("实时凭证不属于当前录像或历史库")
    archive=SimpleNamespace(db=folder/"scratch.sqlite",sha256=ticket["source"],canonical_names={},
                            events=[dict(id=key,status="verified")])
    if archive82.verified_ids(archive,ticket["total"])!=[key]:
        raise ValueError("结算证据不一致")
    segment=ticket["segment"]
    frames=ticket["frames"]
    clock={f["index"]:f["stamp"] for f in frames}
    scope=SimpleNamespace(base=archive,log_hash=archive.sha256,starts=[segment["start"]],segments=[segment],clock=clock)
    def guard(db,hand,origin):
        if (fingerprint(db,key)!=ticket["digest"] or origin["locator"]!=str(source)
                or [hand["sb"],hand["bb"]]!=config["blinds"] or hand["mode"]!=config["game"]):
            raise ValueError("逐手账本或玩法已改变")
        CaptureScope.check(scope,db,hand,origin)
        raw=json.loads(hand["raw_json"])
        if (list(clock)!=list(range(raw["start"],raw["receipt_frames"][-1]+1))
                or any(a["stamp"]>=b["stamp"] or b["stamp"]-a["stamp"]>=2_000_000_000
                       for a,b in zip(frames,frames[1:]))):
            raise Pending("帧时间轴不连续")
        for row in db.execute("SELECT * FROM roster WHERE hand_id=?",(key,)):
            seat=row["ordinal"]-1
            evidence=[f for f in frames if f["names"][seat]]
            if (not evidence or any(f["names"][seat]!=row["observed_name"] for f in evidence)
                    or not any(f["status"][seat]=="known" or f["manual"][seat] for f in evidence)):
                raise Pending("身份未确认或手内出现变动")
    from .dedup143 import duplicate
    return replay_import.import_verified(archive.db,history,[key],guard=guard,target_guard=identities,
                                         duplicate_check=duplicate)
