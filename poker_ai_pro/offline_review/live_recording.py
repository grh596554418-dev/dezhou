"""Record the panel's frames and archive them after capture stops."""
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from threading import Lock
from uuid import uuid4
import json

import cv2
import numpy as np

from ..calibration import H5_831, H5_ENCODED_SIZE
from ..audit import hash_file
from ..history.pending_replays import DEFAULT_PENDING, sync_pending
from . import import183
from ..inspection import offline_frames
from ..replay_archive import ReplayArchive
from ..replay_cues import ReplayVision
from ..state import StateTracker
from .identities import SeatIdentity
from .capture_scope93 import CaptureScope
from . import archive82


# The desktop creates one archive worker. Serialize repeated submissions in
# the same process as well. Database import still performs its own deduplication.
_archive_lock = Lock()


class LiveRecording:
    def __init__(self, parent):
        directory = parent / (datetime.now().strftime("%Y%m%d_%H%M%S_") + uuid4().hex[:8])
        directory.mkdir(parents=True)
        self.video = directory / "video.mp4"
        self.count = 0
        self.last_decision = None
        self._closed = False
        self._failure = None
        self._first = self._last = -1
        self._digest = sha256()
        self._status = dict(version=82,stage="recording",sealed=False,total=0,processed=0,
                            attempt=0,error=None)
        archive82.save(self.video,self._status)
        self.writer = cv2.VideoWriter(str(self.video), cv2.VideoWriter_fourcc(*"mp4v"), 2, H5_ENCODED_SIZE)
        if not self.writer.isOpened():
            self.writer.release()
            raise OSError(f"Could not create recording: {self.video}")
        try:
            self.log = self.video.with_name("frames.jsonl").open("xb")
        except OSError:
            self.writer.release()
            raise

    def capture(self, frame, timestamp, identities):
        if self._closed or self._failure:
            raise ValueError("Recording is no longer writable.")
        try:
            names = [{"raw": row.raw, "name": row.name, "manual": row.manual} for row in identities]
            archive82.frame_row(timestamp,names,self._last)
            if frame.mode!="RGB" or frame.size!=H5_ENCODED_SIZE:
                raise ValueError("Recording has an unexpected frame layout.")
            line = (json.dumps([timestamp,names],ensure_ascii=False,allow_nan=False)+"\n").encode("utf-8")
            self.writer.write(cv2.cvtColor(np.asarray(frame),cv2.COLOR_RGB2BGR))
            if self.log.write(line)!=len(line):
                raise OSError("Incomplete frame evidence write.")
            self._digest.update(line)
        except Exception as exc:
            self._failure = f"{type(exc).__name__}: {exc}"
            self._status.update(stage="failed",error=self._failure,total=self.count)
            archive82.save(self.video,self._status)
            raise ValueError(self._failure) from exc
        if not self.count:
            self._first = timestamp
        self._last = timestamp
        self.count += 1

    def record_decision(self, frame, hand, street, recommendation):
        key = hand, street, recommendation
        if self.last_decision == key:
            return
        with self.video.with_name("decisions.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(dict(frame=frame, hand=hand, street=street,
                                      recommendation=recommendation[0], evidence=recommendation[1]),
                                 ensure_ascii=False)+"\n")
        self.last_decision = key

    def close(self):
        if self._closed:
            if self._failure:
                raise ValueError(self._failure)
            return
        self._closed = True
        try:
            try:
                self.writer.release()
            finally:
                self.log.close()
            if self._failure:
                raise ValueError(self._failure)
            self._status.update(stage="sealed" if self.count else "empty",sealed=bool(self.count),
                                total=self.count,first_ns=self._first,last_ns=self._last,
                                frames_sha256=self._digest.hexdigest(),video_sha256=hash_file(self.video))
            archive82.save(self.video,self._status)
        except Exception as exc:
            self._failure = f"{type(exc).__name__}: {exc}"
            self._status.update(stage="failed",sealed=False,error=self._failure,total=self.count)
            archive82.save(self.video,self._status)
            raise ValueError(self._failure) from exc


def archive_recording(video, archive_db, history_db, pending_db=None, *, progress=None, workers=None):
    """Process only this explicitly selected sealed session, including retries."""
    video = Path(video)
    with _archive_lock:
        audit = archive82.Progress(video,progress)
        state = audit.state
        previous = state.get("result")
        total = state["total"]
        targets = [str(Path(p).resolve()) for p in
                   (archive_db,history_db,pending_db if pending_db is not None else DEFAULT_PENDING)]
        try:
            state.pop("failed_stage",None)
            audit.update("validating",attempt=state["attempt"]+1)
            archive82.verify_files(video,state)
            if len(set(map(Path,targets)))!=3:
                raise ValueError("Archive, pending queue and history must be separate.")
            if previous and state.get("targets")==targets:
                from . import report263
                if not all(Path(p).is_file() for p in targets[:2]):
                    raise ValueError("原回放库或历史库缺失，不能复用本场归档")
                reused = report263.reuse(video,state,archive_db,history_db,previous)
                audit.update("completed",total)
                return reused
            result = _read(video,archive_db,history_db,pending_db,audit,workers=workers)
            audit.update("completed",total,result=result,targets=targets)
            return result
        except Exception as exc:
            audit.update("failed",state["processed"],error=f"{type(exc).__name__}: {exc}",
                         failed_stage=state["stage"])
            raise


def _read(video,archive_db,history_db,pending_db,audit,*,workers=None):
    state = audit.state
    total = state["total"]
    # Decoder offsets describe the constant playback rate only. The actual
    # capture intervals are variable and come exclusively from frames.jsonl.
    metadata = cv2.VideoCapture(str(video))
    try:
        if (not metadata.isOpened() or metadata.get(cv2.CAP_PROP_FRAME_COUNT)!=total
                or metadata.get(cv2.CAP_PROP_FPS)!=2.):
            raise ValueError("Recording frame count or playback rate disagrees with capture.")
    finally:
        metadata.release()
    audit.update("reading")
    reader = ReplayVision(H5_831, None, None, (0, 0, *H5_ENCODED_SIZE), read_table_id=True)
    archive = ReplayArchive(archive_db, video, identity_db=history_db)
    from . import reconcile145, hands178
    marks=[]
    cfg=reconcile145.configure(video,archive,history_db)
    opposite=set()
    scope = CaptureScope(archive, state, StateTracker)
    if archive.sha256!=state["video_sha256"]:
        raise ValueError("Video changed during archive setup.")
    from .archive159 import count, decoded, observations
    frames = decoded(video,total) if count(total,workers)>1 else offline_frames(video,0,1)
    evidence = archive82.read_evidence(video,state)
    state["recognition159"]={}
    stream=observations(frames,evidence,reader,video,total,workers,state["recognition159"],with_canvas=True)
    try:
        for index,frame,names,observation,canvas in stream:
            marks.append(hands178.read(observation))
            identities = tuple(SeatIdentity(**name) for name in names)
            if cfg and cfg["game"]=="standard" and reconcile145.contrary(observation):
                opposite.add(index)
            if canvas is None:
                scope.capture(index, frame, observation, identities)
            else:
                scope.capture(index, frame, observation, identities, canonical=canvas)
            if (index+1)%25==0 or index+1==total:
                audit.update("reading",index+1)
    finally:
        stream.close()
        frames.close()
        evidence.close()
    scope.finish()
    audit.update("pending",total)
    pending = sync_pending(archive_db) if pending_db is None else sync_pending(archive_db, pending_db)
    audit.update("importing",total)
    archive82.verify_files(video,state)
    hand_ids = archive82.verified_ids(archive,total)
    report178 = hands178.write(video,state,archive,marks)
    from ..history import store
    from . import import263, report263, session185, whole262
    primary_backup=None
    if hand_ids:
        with store.transaction(Path(history_db)) as db:
            primary_backup=import263._backup(Path(history_db),db)
    if cfg:
        result=reconcile145.reconcile(video,archive,history_db,hand_ids,scope.check,cfg,opposite,scope.clock)
    else:
        result = import183.commit(archive,history_db,hand_ids,scope.check,bound=False)
    from . import review182
    review = review182.run(video,state,history_db,report178,workers=workers)
    summary183 = import183.write(video,state,archive,result,report178,review)
    result.pop("decisions183")
    if review["status"]=="failed":
        raise ValueError("二次复核失败，原片段已保留，可重试。"+review.get("error",""))
    # Older auxiliary-only reports may describe possible hands, but cannot grant authority.
    if review.get("path") and import183._bound(video,state,review).get("schema")!=182:
        review=dict(status="failed",error="复核清单版本不支持整手写入",scanned=0,verified=0)
    whole=whole262.build(video,state,archive,history_db,report178,review)
    summary262=whole262.publish_built(video,whole)
    addition=import263.commit(video,state,archive,history_db,report178,review,whole,opposite=opposite)
    covered=report263.primary_coverage(video,state,history_db,report178,summary183,whole)
    receipt=report263.build(video,state,summary183,whole,addition,
                            original_coverage=covered,primary_backup=primary_backup)
    summary263=report263.publish(video,receipt)
    summary185=session185.publish(video,state,summary183,review,marks,coverage=receipt)
    return {**result, "inserted": summary263["inserted"], "skipped": summary263["existing"]+summary263["blocked"],
            "pending": summary263["held"],"pending_fragments":pending,
            "archived": len(archive.events), "import183": summary183,
            "hands178": report178, "review182": review, "session185": summary185,
            "whole262": summary262, "import263": summary263}
