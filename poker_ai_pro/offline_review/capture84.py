"""Worker-owned desktop capture. Polling transfers ownership of the newest PIL frame.

The capture timestamp measures the start of the actual grab, not the time Tk
eventually consumes it. An unchanged DXGI surface produces no frame at all.
"""
from collections import deque
from contextlib import closing
from threading import Condition, Event, Lock, Thread
from time import perf_counter_ns

from PIL import Image

from ..calibration import H5_ENCODED_SIZE
from ..capture import CaptureError


# DXcam.create caches one camera per adapter/output even across capture threads.
# A quick pause and resume must not race the old worker's release().
_DX_LEASE = Lock()
_DX_WARMUP = 2
_DX_EMPTY_NS = 1_000_000_000


def _open_mss():
    from mss import mss
    return mss()


def _open_dxcam():
    import dxcam
    camera=dxcam.create(output_color="RGB")
    if camera is None or getattr(camera,"is_capturing",False) is True:
        raise RuntimeError("DXcam is unavailable or already streaming")
    return camera


def _normalise(shot,backend,width,height):
    if backend=="dxcam":
        if shot.shape!=(height,width,3) or str(shot.dtype)!="uint8":
            raise ValueError("DXcam supplied an unexpected RGB frame")
        raw=Image.fromarray(shot)
    else:
        if tuple(shot.size)!=(width,height):
            raise ValueError("MSS supplied an unexpected frame size")
        # Native BGRX conversion removes MSS's Python channel shuffle.
        # A new RGB buffer always belongs to the caller, never the driver.
        native = getattr(shot,"raw",None)
        raw = (Image.frombytes("RGB",shot.size,bytes(native),"raw","BGRX")
               if isinstance(native,(bytes,bytearray)) and len(native)==width*height*4
               else Image.frombytes("RGB",shot.size,shot.rgb))
    if raw.size==H5_ENCODED_SIZE:
        return raw
    with closing(raw):
        return raw.resize(H5_ENCODED_SIZE,Image.Resampling.BICUBIC)


def _region(provider):
    try:
        left,top,width,height=provider()
    except CaptureError:
        raise
    except Exception as exc:
        raise CaptureError("capture_unavailable",f"无法定位采集区域 · {exc}") from exc
    if any(type(v) is not int for v in (left,top,width,height)) or width<=0 or height<=0:
        raise CaptureError("layout_mismatch","采集区域无效")
    return left,top,width,height


def _close_frames(items):
    for frame,_ in items:
        frame.close()


class DesktopCapture:
    """Nonblocking single-consumer API. Start a new instance for each session."""
    def __init__(self,region,*,backend="mss",interval_ms=100,capacity=1,fast_scan=False,continuous=None):
        if backend not in ("mss","dxcam") or not callable(region):
            raise ValueError("Expected a region provider and mss or dxcam")
        if type(interval_ms) is not int or interval_ms<=0 or type(capacity) is not int or capacity not in range(1,5):
            raise ValueError("Expected a positive millisecond interval and one to four frame slots")
        self._region=region
        self._interval=interval_ms*1_000_000
        self._continuous=continuous
        self._capacity=capacity
        self._backend=backend
        self._stop=Event()
        self._lock=Lock()
        self._pending=deque()
        self._scan_ready=Condition(self._lock)
        self._scan_worker=None
        self._staged=None
        self._thread=Thread(target=self._run,name="desktop-capture84",daemon=True)
        self._started=False
        self._error=None
        self.last_timing=None
        self._fast_enabled = fast_scan
        self._scanner = self._notice = None
        self._canonical = self._pending_canonical = None
        self._last_clear_seq = -1
        # A bounded revocation chain survives replacement by newer pixels.
        # Keep no images, player names or values usable as decision inputs.
        self._revocations186 = deque(maxlen=24)
        self._source_floor = -1
        self._overrun_floor = -1
        self._freeze = None
        self._freeze_gap_seq = -1
        self._fast_start = None
        # Accumulate even the intervals of images replaced before Tk polls.
        self._last_grab_ns = None
        self._max_interval_ns = None
        self._overwritten = 0
        self._stats=dict(requested=backend,backend=backend,fallback_reason=None,captured=0,
                         delivered=0,dropped=0,empty=0,warmup=0,capacity=capacity,error=None)
        if fast_scan:
            from .freeze92 import FreezeMonitor
            self._freeze = FreezeMonitor()
            self._stats.update(scan_overruns=0,scan_rejected=0,fast_scans=0,fast_valid=0,fast_clears=0,fast_hz=None,fast_valid_hz=None,
                               freeze_events=0,blocked_frames=0,recovered_events=0)

    def start(self):
        with self._lock:
            if self._started or self._stop.is_set():
                raise RuntimeError("Capture session already started or closed")
            self._started=True
            if self._fast_enabled:
                self._scan_worker=Thread(target=self._scan_loop,name="capture-fast177",daemon=True)
                self._scan_worker.start()
            try:
                self._thread.start()
            except Exception:
                self._stop.set()
                self._scan_ready.notify_all()
                raise
        return self

    def is_alive(self):
        return self._thread.is_alive() or bool(self._scan_worker and self._scan_worker.is_alive())

    def wait_closed(self,timeout):
        """For tests and shutdown observers. Tk only needs close()."""
        if self._started:
            start=perf_counter_ns()
            self._thread.join(timeout)
            if self._scan_worker:
                rest = None if timeout is None else max(0,timeout-(perf_counter_ns()-start)/1e9)
                self._scan_worker.join(rest)
        return not self.is_alive()

    def stats(self):
        with self._lock:
            return dict(self._stats,queued=len(self._pending))

    def _discard_locked(self):
        stale=list(self._pending)
        self._pending.clear()
        self._pending_canonical = None
        self._stats["dropped"]+=len(stale)
        return stale

    def _discard_staged_locked(self):
        if self._staged is None:
            return []
        item,self._staged=self._staged,None
        self._stats["dropped"]+=1
        return [item]

    def close(self):
        self._stop.set()
        with self._lock:
            stale=self._discard_locked()+self._discard_staged_locked()
            self._scan_ready.notify_all()
            self._canonical = self._notice = self._freeze = None
        _close_frames(stale)

    def _revoke186_locked(self, notice):
        event = dict(previous_clear_seq=self._last_clear_seq,
                     changed=tuple(notice.get("changed") or ()),
                     regions=tuple(notice.get("regions") or ()),
                     freeze92=dict(notice.get("freeze92") or {}))
        for name in ("seq","capture_ns","status","reason","geometry","board_count","clear"):
            event[name] = notice.get(name)
        self._revocations186.append(event)
        self._last_clear_seq = notice["seq"]

    def latest_notice(self):
        """The last invalidating sequence survives replacement of a pending frame."""
        with self._lock:
            if self._error is not None:
                status,message,details=self._error
                raise CaptureError(status,message,**details)
            if self._notice is None:
                return None
            notice = self._notice.copy()
            if "freeze92" in notice:
                notice["freeze92"] = notice["freeze92"].copy()
            notice["revocations186"] = tuple(dict(e,freeze92=e["freeze92"].copy())
                                               for e in self._revocations186)
            return notice

    def take_canonical(self):
        """Transfer the read-only normalized BGR canvas of the last successful poll once."""
        with self._lock:
            canvas, self._canonical = self._canonical, None
            return canvas

    def evidence_only(self, seq):
        # OCR may already be processing this frame when we revoke it.
        with self._lock:
            return seq < max(self._source_floor,self._overrun_floor)

    def _invalidate_locked(self, reason):
        if self._fast_enabled and not self._stop.is_set():
            # A boundary can precede the next usable camera image.
            seq = self._stats["captured"]
            if reason=="scan_overrun":
                self._overrun_floor=seq
            else:
                self._source_floor=seq
            self._notice = dict(status="invalidated", reason=reason, clear=True, refresh=True,
                                seq=seq,last_clear_seq=seq,capture_ns=None,changed=(),regions=())
            self._revoke186_locked(self._notice)
            self._scanner = None

    def poll(self):
        """Return None or (continuous index, grab start, owned PIL image, source, mode)."""
        with self._lock:
            if self._stop.is_set():
                return None
            if self._error is not None:
                status,message,details=self._error
                raise CaptureError(status,message,**details)
            if not self._pending:
                return None
            frame,timing=self._pending.pop()
            self._canonical = self._pending_canonical
            stale=self._discard_locked()
            index=self._stats["delivered"]
            self._stats["delivered"]+=1
            self.last_timing=dict(timing,polled_ns=perf_counter_ns(),
                                  worker_max_interval_ns=self._max_interval_ns,
                                  queue_skipped=self._stats["dropped"]-self._stats["warmup"]-self._overwritten)
            self._max_interval_ns = None
            self._overwritten = self._stats["dropped"]-self._stats["warmup"]
        _close_frames(stale)
        return index,timing["capture_ns"],frame,"desktop","live"

    def _publish(self,frame,timing):
        if self._continuous is not None and not self._stop.is_set():
            self._continuous.offer(frame,timing)
        asynchronous = self._scan_worker is not None
        with self._lock:
            stamp=timing["capture_ns"]
            if self._last_grab_ns is not None:
                self._max_interval_ns=max(self._max_interval_ns or 0,stamp-self._last_grab_ns)
            self._last_grab_ns=stamp
            if self._stop.is_set() or self._error:
                frame.close()
                return
            if asynchronous:
                stale=[]
                if self._staged:
                    # This missed image might have revoked the displayed action.
                    # Revoke before overwriting. Reject any older scan in flight.
                    stale=self._discard_staged_locked()
                    for _,older in self._pending:
                        older["scan_evidence_only"]=True
                    self._stats["scan_overruns"]+=1
                    self._invalidate_locked("scan_overrun")
                self._staged=(frame,timing)
                self._scan_ready.notify()
            timing["seq"]=self._stats["captured"]
            self._stats["captured"]+=1
        if asynchronous:
            _close_frames(stale)
        else:
            self._scan(frame,timing)

    def _scan_loop(self):
        while True:
            with self._scan_ready:
                self._scan_ready.wait_for(lambda:self._staged is not None or self._stop.is_set() or self._error)
                if self._stop.is_set() or self._error:
                    return
                frame,timing=self._staged
                self._staged=None
            timing["scan_start_ns"]=perf_counter_ns()
            try:
                self._scan(frame,timing)
            except Exception as exc:
                self._fail(exc)
                return
            finally:
                del frame,timing

    def _scan(self,frame,timing):
        stamp=timing["capture_ns"]
        seq=timing["seq"]
        canvas = notice = None
        monitor = self._freeze
        if monitor is not None and not self._stop.is_set():
            # A boundary may invalidate this scan while CV is running.
            try:
                from ..fast90 import FastScan
                from ..vision import normalized
                scanner=self._scanner
                if scanner is None:
                    self._scanner=scanner=FastScan()
                canvas = normalized(frame)
                canvas.setflags(write=False)
                timing["normalized_ns"] = perf_counter_ns()
                source = ("desktop", timing["backend"], tuple(timing["region"]))
                notice = scanner.read(None,timing["capture_ns"],source=source,
                                            seq=seq,frame=canvas)
                freeze = monitor.check(frame, timing["capture_ns"], source)
                if freeze["gap"]:
                    self._freeze_gap_seq = seq
                freeze["gap_seq"] = self._freeze_gap_seq
                if freeze["gap"] or freeze["status"] == "recovered":
                    notice.update(clear=True, refresh=True)
                timing["freeze92"] = freeze
                timing["ready_ns"] = perf_counter_ns()
            except Exception as exc:
                frame.close()
                raise CaptureError("capture_unavailable", f"快速读图失败 · {type(exc).__name__}") from exc
        with self._lock:
            if self._stop.is_set() or self._error or seq < self._source_floor:
                stale=[(frame,timing)]
                if self._fast_enabled:
                    self._stats["scan_rejected"]+=1
            else:
                if seq < self._overrun_floor:
                    # Maintain a primary evidence stream even under sustained
                    # overload. No obsolete cue, identity or advice is adopted.
                    timing["scan_evidence_only"]=True
                    self._stats["scan_rejected"]+=1
                elif notice is not None:
                    if notice["clear"]:
                        self._revoke186_locked(dict(notice,seq=timing["seq"],freeze92=freeze))
                    self._notice = dict(notice,last_clear_seq=self._last_clear_seq,freeze92=freeze.copy())
                    timing["fast90"] = dict(self._notice,freeze92=freeze.copy())
                    self._stats["freeze_events"] += int(freeze["gap"])
                    self._stats["blocked_frames"] += int(freeze["blocked"])
                    self._stats["recovered_events"] += int(freeze["status"] == "recovered")
                    self._stats["fast_scans"] += 1
                    self._stats["fast_valid"] += int(notice["status"] == "ok" and not freeze["blocked"])
                    self._stats["fast_clears"] += int(notice["clear"])
                    if self._fast_start is None:
                        self._fast_start = stamp
                    elapsed = (timing["ready_ns"]-self._fast_start)/1e9
                    if elapsed > 0 and self._stats["fast_scans"] > 1:
                        self._stats["fast_hz"] = round(self._stats["fast_scans"]/elapsed,2)
                        self._stats["fast_valid_hz"] = round(self._stats["fast_valid"]/elapsed,2)
                stale=[self._pending.popleft()] if len(self._pending)==self._capacity else []
                self._pending_canonical = canvas
                self._pending.append((frame,timing))
            self._stats["dropped"]+=len(stale)
        _close_frames(stale)

    def _fail(self,exc):
        with self._lock:
            status=getattr(exc,"status","capture_unavailable")
            message=str(exc) or type(exc).__name__
            self._error=status,message,getattr(exc,"details",{})
            self._stats["error"]=message
            self._canonical = self._notice = self._freeze = None
            stale=self._discard_locked()+self._discard_staged_locked()
            self._scan_ready.notify_all()
        _close_frames(stale)

    def _fallback(self,exc):
        with self._lock:
            self._backend="mss"
            self._stats.update(backend="mss",fallback_reason=f"{type(exc).__name__}: {exc}")
            stale=self._discard_locked()+self._discard_staged_locked()
            self._invalidate_locked("driver_fallback")
        _close_frames(stale)

    def _dx(self):
        if not _DX_LEASE.acquire(blocking=False):
            raise RuntimeError("DXcam camera still in use")
        try:
            camera=_open_dxcam()
            try:
                self._loop(camera,"dxcam")
            finally:
                camera.release()
        finally:
            _DX_LEASE.release()

    def _run(self):
        try:
            if self._backend=="dxcam":
                try:
                    self._dx()
                except CaptureError:
                    # Missing/invalid target window cannot be fixed by another backend.
                    raise
                except Exception as exc:
                    if not self._stop.is_set():
                        self._fallback(exc)
            if not self._stop.is_set():
                camera=_open_mss()
                try:
                    self._loop(camera,"mss")
                finally:
                    camera.close()
        except Exception as exc:
            if not self._stop.is_set():
                self._fail(exc)

    def _loop(self,camera,backend):
        previous=None
        empty_since=None
        warmup=_DX_WARMUP if backend=="dxcam" else 0
        while not self._stop.is_set() and self._error is None:
            request=perf_counter_ns()
            left,top,width,height=area=_region(self._region)
            if previous is not None and area!=previous:
                with self._lock:
                    stale=self._discard_locked()+self._discard_staged_locked()
                    self._invalidate_locked("source_change")
                _close_frames(stale)
            previous=area
            if self._stop.is_set():
                return
            started=perf_counter_ns()
            if backend=="dxcam":
                shot=camera.grab(region=(left,top,left+width,top+height),new_frame_only=True)
            else:
                shot=camera.grab(dict(left=left,top=top,width=width,height=height))
            snapshot=perf_counter_ns()
            if self._stop.is_set():
                return
            if shot is None and backend=="dxcam":
                with self._lock:
                    self._stats["empty"]+=1
                if empty_since is None:
                    empty_since=snapshot
                if snapshot-empty_since>=_DX_EMPTY_NS:
                    raise RuntimeError("DXcam 连续 1 秒没有新帧")
            else:
                empty_since=None
                if warmup:
                    # The first two nonempty DXGI grabs can contain startup pixels.
                    warmup-=1
                    with self._lock:
                        self._stats["captured"]+=1
                        self._stats["dropped"]+=1
                        self._stats["warmup"]+=1
                else:
                    frame=_normalise(shot,backend,width,height)
                    timing=dict(backend=backend,region=area,request_ns=request,capture_ns=started,
                                snapshot_ns=snapshot,ready_ns=perf_counter_ns())
                    self._publish(frame,timing)
                    del frame
                del shot
            self._stop.wait(max(0,request+self._interval-perf_counter_ns())/1e9)

