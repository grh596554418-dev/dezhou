"""Independent desktop evidence. It never changes the primary frame index.

One producer owns the capture image and transfers a separate copy before
scanning. Only the writer touches the codec. Source clocks, not the container
playback FPS, bind both recordings. No identities are propagated to new frames.
"""
import json
from pathlib import Path
from queue import Empty, Queue
from shutil import disk_usage
from threading import Event, Lock, Thread

import cv2
import numpy as np

from ..audit import hash_file
from ..calibration import H5_ENCODED_SIZE
from .. import batch115
from . import archive82

MOVIE = "continuous176.mp4"
INDEX = "continuous176.jsonl"
SEAL = "continuous176.json"
RESERVE = 1024**3
FPS = 10.


def _check_video(path, count):
    cap = cv2.VideoCapture(str(path))
    try:
        if (not cap.isOpened() or cap.get(cv2.CAP_PROP_FRAME_COUNT) != count
                or cap.get(cv2.CAP_PROP_FPS) != FPS
                or tuple(cap.get(k) for k in (cv2.CAP_PROP_FRAME_WIDTH,cv2.CAP_PROP_FRAME_HEIGHT)) != H5_ENCODED_SIZE):
            raise ValueError("辅助视频的帧数或格式异常")
    finally:
        cap.release()


def rows(video):
    """Ordinal in this stream is the zero-based frame of MOVIE, never video.mp4."""
    last_ns = last_seq = -1
    with Path(video).with_name(INDEX).open(encoding="utf8") as log:
        for line in log:
            ns,seq,backend,region = json.loads(line)
            if (type(ns) is not int or ns<=last_ns or type(seq) is not int or seq<=last_seq
                    or backend not in ("dxcam","mss") or not isinstance(region,list)
                    or len(region)!=4 or any(type(v) is not int for v in region) or min(region[2:])<=0):
                raise ValueError("辅助录像时间或来源异常")
            yield ns,seq,backend,tuple(region)
            last_ns,last_seq = ns,seq


def verify(video, state):
    """Use alongside archive82.verify_files on the same sealed primary.

    A valid file may have holes. A sequence skip, a changed source, or a
    timestamp gap must never authorize bridging a missing action.
    """
    video = Path(video)
    manifest = video.with_name(SEAL)
    paths = [video.with_name(n) for n in (MOVIE,INDEX)]
    if not manifest.exists() and not any(p.exists() for p in paths):
        return None
    record = batch115.read(manifest)
    if (not isinstance(record,dict) or record.get("schema")!=176 or record.get("sealed") is not True
            or state.get("sealed") is not True
            or any(not state.get(k) or record.get(k)!=state[k] for k in ("video_sha256","frames_sha256","total"))
            or any(type(record.get(k)) is not int or record[k]<0 for k in ("count","dropped"))
            or not record["count"] or any(p.is_symlink() or not p.is_file() for p in paths)
            or hash_file(paths[0])!=record.get("movie_sha256") or hash_file(paths[1])!=record.get("index_sha256")):
        raise ValueError("辅助录像与封存证据不符")
    _check_video(paths[0],record["count"])
    first = last = seq = None
    n = 0
    for ns,seq,_,_ in rows(video):
        if not n:
            first = ns
        last = ns
        n += 1
    if (n!=record["count"] or seq>=n+record["dropped"] or
            (first,last)!=(record.get("first_ns"),record.get("last_ns"))):
        raise ValueError("辅助时间轴与封存帧数不符")
    return record


class Continuous:
    """Bounded producer queue. Only the archive worker waits for a drain."""
    def __init__(self, video, capacity=6):
        if type(capacity) is not int or not 1<=capacity<=12:
            raise ValueError("Invalid continuous buffer")
        self.video = Path(video)
        self.movie, self.index = (self.video.with_name(n) for n in (MOVIE,INDEX))
        self._q = Queue(capacity)
        self._lock = Lock()
        self._stop = Event()
        self.error = None
        self._sent = self.count = self.dropped = self.size = 0
        self.first = self.last = None
        self._finished = False
        self._worker = Thread(target=self._write,daemon=True,name="continuous176")
        self._worker.start()

    def _fail(self, exc):
        self.error = f"{type(exc).__name__} · {exc}"
        self._stop.set()

    def offer(self, frame, timing):
        with self._lock:
            if self._stop.is_set():
                return
            seq = self._sent
            self._sent += 1
            if self._q.full():
                self.dropped += 1
                return
            try:
                if frame.mode!="RGB" or frame.size!=H5_ENCODED_SIZE:
                    raise ValueError("辅助帧尺寸异常")
                row = (timing["capture_ns"],seq,timing["backend"],tuple(timing["region"]))
                self._q.put_nowait((frame.copy(),row))
            except Exception as exc:
                self._fail(exc)

    def stop(self):
        with self._lock:
            self._stop.set()

    def _write(self):
        writer = None
        try:
            if self.movie.exists() or self.video.with_name(SEAL).exists():
                raise FileExistsError("已有辅助录像")
            with self.index.open("xb") as out:
                while not self._stop.is_set() or not self._q.empty():
                    try:
                        image,row = self._q.get(timeout=.1)
                    except Empty:
                        continue
                    try:
                        ns = row[0]
                        if self.last is not None and ns<=self.last:
                            raise ValueError("辅助帧时序异常")
                        if self.count%30==0:
                            if disk_usage(self.video.parent).free<RESERVE:
                                raise OSError("可用空间不足 1 GiB，停止辅助录制")
                            if writer is not None:
                                self.size = self.movie.stat().st_size
                        if writer is None:
                            writer = cv2.VideoWriter(str(self.movie),cv2.VideoWriter_fourcc(*"mp4v"),FPS,H5_ENCODED_SIZE)
                            if not writer.isOpened():
                                raise OSError("辅助编码器启动失败")
                        writer.write(cv2.cvtColor(np.asarray(image),cv2.COLOR_RGB2BGR))
                        line = (json.dumps(row)+"\n").encode()
                        if out.write(line)!=len(line):
                            raise OSError("辅助索引写入异常")
                        if self.count==0:
                            self.first = ns
                        self.last = ns
                        self.count += 1
                    finally:
                        image.close()
        except Exception as exc:
            self._fail(exc)
        finally:
            self.stop()
            while not self._q.empty():
                self._q.get_nowait()[0].close()
            if writer is not None:
                try:
                    writer.release()
                    self.size = self.movie.stat().st_size
                except Exception as exc:
                    self._fail(exc)

    def close(self):
        self.stop()
        self._worker.join()
        if self._finished:
            return
        self._finished = True
        data = dict(schema=176,sealed=False,count=self.count,dropped=self.dropped,
                    first_ns=self.first,last_ns=self.last)
        try:
            if not self.error and self.count:
                state = json.loads(archive82.state_path(self.video).read_bytes())
                if state.get("sealed") is not True or self.count+self.dropped!=self._sent:
                    raise ValueError("录制未完整封存")
                _check_video(self.movie,self.count)
                data.update(movie_sha256=hash_file(self.movie),index_sha256=hash_file(self.index),
                            video_sha256=state["video_sha256"],frames_sha256=state["frames_sha256"],
                            total=state["total"],sealed=True)
        except Exception as exc:
            self._fail(exc)
        try:
            batch115.publish(self.video.with_name(SEAL),dict(data,error=self.error))
        except Exception as exc:
            self._fail(exc)

    def summary(self):
        text = f"独立录像 {self.count} 帧 · 跳过 {self.dropped} · {self.size/1048576:.1f} MiB"
        return text+" · 异常 "+self.error if self.error else text
