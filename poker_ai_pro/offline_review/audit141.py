"""Bounded, ordered live evidence lane. No Tk access from worker threads."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from threading import BoundedSemaphore, Lock

from .. import batch115 as files
from ..replay_archive import ReplayArchive
from ..state import StateTracker
from .capture_scope93 import CaptureScope


def interrupted(panel,state,capture_audit,isolated):
    tracker=panel.tracker
    return bool(isolated or getattr(panel,"_recheck138",False)
                or capture_audit and capture_audit.get("gap_reason")
                or state.status=="table_rules_conflict"
                or any((getattr(tracker,field,None) or {}).get("status")=="conflict"
                       for field in ("rules139","eligibility140")))


class Audit:
    def __init__(self,video,history,game,blinds,*,capacity=12):
        self.video,self.history=Path(video).resolve(),Path(history).resolve()
        self.folder=self.video.parent/"audit141"
        self.game=game.replace("-","_")
        self.blinds=list(map(int,blinds.split("/")))
        if self.game not in ("standard","classic_squid") or self.blinds not in ([2,4],[3,6]):
            raise ValueError("Unconfirmed rules")
        self.lock=Lock()
        self.stats=dict(frames=0,verified=0,pending=0,inserted=0,skipped=0,error=None,
                        directory=str(self.folder),closed=False)
        self.slots=BoundedSemaphore(capacity)
        self.closed=False
        self.worker=ThreadPoolExecutor(max_workers=1,thread_name_prefix="hands141")
        self.frames=deque(maxlen=512)
        self.session_lock=None
        self.worker.submit(self._run,self._open)

    def snapshot(self):
        with self.lock:
            s=self.stats.copy()
        s["summary"]=("逐手审核中止，保留录像复核" if s["error"] else
                      f"逐手核验 {s['verified']} · 新增 {s['inserted']} · 待定 {s['pending']}")
        return s

    def _fail(self,exc):
        with self.lock:
            if not self.stats["error"]:
                self.stats["error"]=f"{type(exc).__name__} · {exc}"

    def _run(self,fn,*args):
        if self.snapshot()["error"]:
            return
        try:
            fn(*args)
        except Exception as exc:
            self._fail(exc)

    def _open(self):
        self.folder.mkdir(exist_ok=False)
        from .recovery144 import recover,exclusive
        lock=exclusive(self.folder)
        lock.__enter__()
        self.session_lock=lock
        source=self.folder/"source.json"
        files.publish(source,dict(kind="live_frame_stream",video=str(self.video),
            game=self.game,blinds=self.blinds,history=str(self.history)))
        self.archive=ReplayArchive(self.folder/"scratch.sqlite",source,identity_db=self.history)
        self.archive.declared_standard142=self.game=="standard"
        self.scope=CaptureScope(self.archive,dict(frames_sha256=self.archive.sha256),StateTracker)
        previous=recover(self.folder.parent.parent,self.history,skip=self.folder)
        with self.lock:
            self.stats["recovery"]=previous
        from .profiles146 import prepare
        prepare(self)

    def submit(self,index,frame,obs,rows,*,stamp,blocked=False):
        if self.closed or self.snapshot()["error"]:
            return False
        if not self.slots.acquire(blocking=False):
            self._fail(BufferError("逐手队列满，后续由完整录像核验"))
            return False
        copy=None
        try:
            copy=frame.copy()
            packet=replace(obs,fields=obs.fields.copy())
            self.worker.submit(self._consume,index,copy,packet,tuple(rows),stamp,blocked)
            return True
        except Exception as exc:
            if copy is not None:
                copy.close()
            self.slots.release()
            self._fail(exc)
            return False

    def _consume(self,index,image,*args):
        try:
            with image:
                self._run(self._frame,index,image,*args)
        finally:
            self.slots.release()

    def _frame(self,index,image,obs,rows,stamp,blocked):
        if (index!=len(self.scope.clock) or stamp!=obs.capture_ns or obs.source_id!="desktop"
                or not obs.frame_id.endswith(":"+str(index)) or len(rows)!=9
                or self.scope.clock and stamp<=self.scope.clock[-1]):
            raise ValueError("采集帧和时间轴不一致")
        if blocked:
            obs=replace(obs,status="capture_interrupted",fields={})
        self.frames.append(dict(index=index,stamp=stamp,blocked=bool(blocked),
            image=sha256(image.tobytes()).hexdigest(),names=[r.name for r in rows],
            manual=[bool(r.manual) for r in rows],status=[r.status for r in rows],
            opposite=any(f.confidence>=.78 and
                (k.startswith("squid.seat.") and f.value=="present" or
                 k=="hand.squid_settlement_animation" and f.value is True or
                 k=="squid.remaining" and type(f.value)==int and f.value>0)
                for k,f in obs.fields.items())))
        before=len(self.archive.events)
        self.scope.capture(index,image,obs,rows)
        with self.lock:
            self.stats["frames"]+=1
        self._events(before)

    def _events(self,before):
        for serial,event in enumerate(self.archive.events[before:],before):
            verified=event["status"]=="verified"
            files.publish(self.folder/f"review-{serial:08}.json",
                          dict(source=self.archive.sha256,event=event,frames=len(self.scope.clock)))
            with self.lock:
                self.stats["verified" if verified else "pending"]+=1
            if verified:
                from .receipt142 import seal,Pending
                from .recovery144 import finalize
                try:
                    ticket=seal(self,event)
                    result=finalize(self.folder,ticket,self.history)
                except Pending as error:
                    files.publish(self.folder/f"pending-{serial:08}.json",dict(id=event["id"],reason=str(error)))
                    with self.lock:
                        self.stats["pending"]+=1
                        self.stats["verified"]-=1
                    continue
                with self.lock:
                    for key in ("inserted","skipped"):
                        self.stats[key]+=result[key]
                if result["inserted"]:
                    from .profiles146 import prepare
                    prepare(self)

    def _end(self):
        before=len(self.archive.events)
        self.scope.finish()
        self._events(before)

    def _release(self):
        try:
            self._run(self._end)
            if not self.snapshot()["error"]:
                files.publish(self.folder/"complete144.json",dict(recovered=False))
        except Exception as exc:
            self._fail(exc)
        finally:
            if self.session_lock is not None:
                self.session_lock.__exit__(None,None,None)
                self.session_lock=None

    def finish(self):
        """Called on the existing archive worker only, never on Tk."""
        if not self.closed:
            self.closed=True
            self.worker.submit(self._release)
            self.worker.shutdown(wait=True)
            with self.lock:
                self.stats["closed"]=True
        return self.snapshot()
