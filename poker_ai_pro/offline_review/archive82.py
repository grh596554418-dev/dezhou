"""Validation and atomic progress for one explicitly requested live recording."""
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4
import json
import os

from ..audit import hash_file
from ..history.store import connect, digest
from ..history.reviewed import verified_actions


def state_path(video):
    return video.with_name("archive82.json")


def save(video, state):
    path = state_path(video)
    tmp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    state["updated_utc"] = datetime.now(timezone.utc).isoformat()
    try:
        with tmp.open("x",encoding="utf-8") as out:
            json.dump(state,out,ensure_ascii=False,allow_nan=False)
            out.flush()
            os.fsync(out.fileno())
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def frame_row(timestamp,names,previous):
    if type(timestamp) is not int or timestamp<0 or timestamp<=previous:
        raise ValueError("Frame timestamps must be strictly increasing nonnegative nanoseconds.")
    if not isinstance(names,list) or len(names)!=9:
        raise ValueError("Expected exactly nine seat identities per frame.")
    for name in names:
        if (not isinstance(name,dict) or set(name)!={"raw","name","manual"}
                or type(name["manual"]) is not bool
                or any(name[k] is not None and not isinstance(name[k],str) for k in ("raw","name"))
                or name["manual"] and not (name["name"] or "").strip()):
            raise ValueError("Malformed recorded seat identity.")


def verify_files(video,state):
    if (state.get("version")!=82 or not state.get("sealed")
            or type(state.get("total")) is not int or state["total"]<1
            or video.name!="video.mp4"):
        raise ValueError("Missing, empty or unfinished recording.")
    if hash_file(video)!=state.get("video_sha256"):
        raise ValueError("Video differs from the closed recording.")
    if hash_file(video.with_name("frames.jsonl"))!=state.get("frames_sha256"):
        raise ValueError("Frame evidence differs from the closed recording.")


def read_evidence(video,state):
    previous = -1
    count = 0
    with video.with_name("frames.jsonl").open(encoding="utf-8") as log:
        for line in log:
            row = json.loads(line)
            if not isinstance(row,list) or len(row)!=2:
                raise ValueError("Malformed recorded frame.")
            timestamp,names = row
            frame_row(timestamp,names,previous)
            if count==0 and timestamp!=state["first_ns"]:
                raise ValueError("Mismatched first frame timestamp.")
            previous = timestamp
            count += 1
            yield timestamp,names
    if count!=state["total"] or previous!=state["last_ns"]:
        raise ValueError("Recording and frame evidence have different lengths or times.")


def verified_ids(archive,total):
    """Recheck evidence against this video, including previously saved replay rows."""
    identifiers = sorted({e["id"] for e in archive.events if e["status"]=="verified"})
    if not identifiers:
        return []
    with closing(connect(archive.db,read_only=True)) as db:
        for key in identifiers:
            row = db.execute("""
                SELECT h.raw_json,h.settlement_json,h.content_hash FROM hands h JOIN sources s ON s.id=h.source_id
                WHERE h.id=? AND s.sha256=? AND h.review_status='verified'
                AND h.legacy_source='offline_replay' AND h.settlement_json IS NOT NULL
                """,(key,archive.sha256)).fetchone()
            if row is None:
                raise ValueError("Verified hand is not bound to this recording.")
            raw = json.loads(row["raw_json"])
            hand = json.loads(row["settlement_json"])
            terminal = raw.get("terminal_frames",[])
            receipt = raw.get("receipt_frames",[])
            frames = raw.get("evidence_frames",[])
            if (raw.get("sha256")!=archive.sha256 or raw.get("pending_reasons")
                    or raw.get("review_basis")!="observed_route_and_receipt"
                    or digest(raw)!=row["content_hash"] or not hand or not frames
                    or len(terminal)!=2 or len(receipt)!=2
                    or any(type(i) is not int or not 0<=i<total for i in frames+terminal+receipt)
                    or not set(terminal+receipt+[raw["start"],raw["end_frame"]])<=set(frames)
                    or not raw["start"]<=raw["end_frame"]==terminal[0]<terminal[1]
                    or not terminal[0]<=receipt[0]<receipt[1]):
                raise ValueError("Verified hand has incomplete or misaligned settlement evidence.")
            # A prior write to the scratch database may have outlived a
            # failed import. Compare its stored events to the settled ledger.
            from ..receipt181 import recheck
            recheck(raw,hand)
            actions,refunds = verified_actions(hand)
            expected = [(a["player"],a["street"],a["kind"],a["amount"]) for a in actions]
            expected += [(seat,actions[-1]["street"],"refund",n) for seat,n in refunds]
            stored = db.execute("""SELECT roster_ordinal,street,kind,amount FROM events
                                 WHERE hand_id=? ORDER BY seq""",(key,))
            if [tuple(r) for r in stored]!=expected:
                raise ValueError("Stored actions disagree with the settled hand.")
    return identifiers


class Progress:
    """A closed session can be retried. A capture still in progress cannot."""
    def __init__(self,video,callback):
        self.video = Path(video)
        self.callback = callback
        self.state = json.loads(state_path(self.video).read_text(encoding="utf-8"))
        if not isinstance(self.state,dict) or self.state.get("sealed") is not True:
            raise ValueError("Recording was not sealed. Automatic import disabled.")

    def update(self,stage,processed=0,*,error=None,**extra):
        status = self.state
        status.update(stage=stage,processed=processed,error=error,**extra)
        save(self.video,status)
        if self.callback:
            try:
                self.callback({key:status[key] for key in
                               ("stage","processed","total","attempt","error")})
            except Exception:
                # Closing a UI while a worker finishes cannot alter its transaction.
                pass
