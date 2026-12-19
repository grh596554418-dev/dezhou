"""Bounded canonical image transport for sealed recordings. Never used during live capture."""
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from itertools import zip_longest
import multiprocessing as mp
import os
import sys

from ..calibration import H5_831, H5_ENCODED_SIZE, REFERENCE_SIZE

BLOCK=4
SIZE=REFERENCE_SIZE[0]*REFERENCE_SIZE[1]*3
MIN_FRAMES=80


def count(total,workers=None):
    """An explicit count can also be used for short parity checks."""
    if workers is None:
        override=os.environ.get("POKER_ARCHIVE_WORKERS","")
        workers=int(override) if override in {str(i) for i in range(1,11)} else None
    if workers is not None and (type(workers)!=int or not 1<=workers<=10):
        raise ValueError("录像识别进程数应为 1 至 10")
    if getattr(sys,"frozen",False) or mp.current_process().daemon:
        return 1
    if workers is None:
        workers=1 if total<MIN_FRAMES else min(8,max(1,(os.cpu_count() or 1)//2))
    return max(1,min(total,workers))



class BGRFrame:
    """Own the exact decoded pixels until the ordered consumer releases this slot."""
    def __init__(self,bgr):
        self.bgr=bgr
        self.size=bgr.shape[1::-1]
        self._image=None

    def pil(self):
        if self._image is None:
            import cv2
            from PIL import Image
            self._image=Image.fromarray(cv2.cvtColor(self.bgr,cv2.COLOR_BGR2RGB))
        return self._image

    def write(self,destination):
        import cv2
        # Channel permutations commute with independent area interpolation.
        # The decoded BGR channels already have the final ordering.
        cv2.resize(self.bgr,REFERENCE_SIZE,dst=destination,interpolation=cv2.INTER_AREA)

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.close()

    def close(self):
        if self._image is not None:
            self._image.close()
            self._image=None
        self.bgr=None


def decoded(video,total):
    """Same OpenCV decoder and video offsets as offline_frames(video,0,1)."""
    import cv2
    import numpy as np
    from ..capture import CaptureError
    if not video.exists():
        raise CaptureError("missing_file",str(video))
    if video.suffix.lower() not in {".mp4",".avi",".mov",".mkv"}:
        raise CaptureError("unsupported_media","Expected a supported video.")
    cap=cv2.VideoCapture(str(video))
    try:
        fps=cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or fps!=2. or cap.get(cv2.CAP_PROP_FRAME_COUNT)!=total:
            raise CaptureError("decode_failed","Recording frame count or playback rate disagrees with capture.")
        for index in range(total):
            ok,image=cap.read()
            if not ok or image is None:
                raise CaptureError("decode_failed",f"Video decoding stopped at frame {index}.")
            if image.shape!=(*H5_ENCODED_SIZE[::-1],3) or image.dtype!=np.uint8:
                raise ValueError("Decoded frame and capture evidence disagree.")
            yield index,round(index*1_000_000_000/fps),BGRFrame(image),str(video),"video_offset"
        if cap.grab():
            raise ValueError("Recording contains extra frames.")
    finally:
        cap.release()


def _canvas(ring):
    import numpy as np
    return np.frombuffer(ring,dtype=np.uint8).reshape(-1,*REFERENCE_SIZE[::-1],3)


def _initialize(ring,ocr_available,shared):
    # Child only. The archive reader uses direct table IDs, no identity OCR or
    # previous-frame boundaries. The only temporal state lives in CaptureScope.
    global _reader,_pixels,_memo
    os.environ["OMP_THREAD_LIMIT"]="1"
    import cv2
    from ..replay_cues import ReplayVision
    from . import ocr159
    cv2.setNumThreads(1)
    _pixels=_canvas(ring)
    _pixels.flags.writeable=False
    _reader=ReplayVision(H5_831,None,None,(0,0,*H5_ENCODED_SIZE),read_table_id=True)
    if _reader.ocr_available!=ocr_available:
        raise RuntimeError("录像进程 OCR 环境不同")
    ocr159.install(shared)
    from . import templates159
    _memo=templates159.install()


def _recognize(block,source):
    # LegacyVision.read checks the source dimensions and calibration, then
    # reads the supplied canonical canvas without accessing the source pixels.
    from types import SimpleNamespace
    from . import ocr159
    original=SimpleNamespace(size=H5_ENCODED_SIZE)
    before=ocr159.stats()
    hits=_memo.hits
    misses=_memo.misses
    rows=[]
    for slot,index,stamp in block:
        rows.append(_reader.read(original,f"live:{index}",source,stamp,canonical=_pixels[slot]))
        ocr159.check()
    after=ocr159.stats()
    return (rows,after["hits"]-before["hits"],after["misses"]-before["misses"],
            _memo.hits-hits,_memo.misses-misses,
            {k:after[k]-before[k] for k in ("shared_hits","shared_writes","shared_skips")})


def _open(n,capacity,reader):
    from . import ocr159
    ctx=mp.get_context("spawn")
    shared=ocr159.create_shared(ctx)
    ring=ctx.RawArray("B",SIZE*capacity)
    executor=ProcessPoolExecutor(max_workers=n,mp_context=ctx,initializer=_initialize,
                                 initargs=(ring,reader.ocr_available,shared))
    return executor,_canvas(ring)


def _valid(obs,index,source,stamp):
    return (obs.frame_id==f"live:{index}" and obs.source_id==source and obs.capture_ns==stamp)


def observations(frames,evidence,reader,video,total,workers,stats,*,with_canvas=False):
    """Yield original images in order. Retire a block after the last consumer."""
    from ..vision import normalized
    n=count(total,workers)
    block_size=1 if n==1 else min(BLOCK,max(1,total//n))
    ahead=n+max(1,n//2)
    capacity=ahead*block_size
    stats.update(workers=n,parallel=0,serial=0,max_inflight=0,fallback=None,
                 block=block_size,ocr_hits=0,ocr_misses=0,template_hits=0,template_misses=0,
                 shared_hits=0,shared_writes=0,shared_skips=0)
    queue=deque()
    pending=[]
    source=str(video)
    pool=pixels=None

    def fallback(exc):
        nonlocal pool
        stats["fallback"]=type(exc).__name__
        if pool is not None:
            pool.shutdown(wait=True,cancel_futures=True)
            pool=None

    def dispatch():
        nonlocal pending
        future=None
        if pool is not None:
            try:
                block=[]
                for index,frame,stamp,_ in pending:
                    slot=index%capacity
                    if isinstance(frame,BGRFrame):
                        frame.write(pixels[slot])
                    else:
                        pixels[slot]=normalized(frame)
                    block.append((slot,index,stamp))
                future=pool.submit(_recognize,block,source)
            except Exception as exc:
                fallback(exc)
        queue.append((pending,future))
        pending=[]
        stats["max_inflight"]=max(stats["max_inflight"],sum(len(b) for b,_ in queue))

    def take():
        batch,future=queue[0]
        if pool is not None:
            try:
                rows,hits,misses,*memo=future.result()
                if len(rows)!=len(batch) or any(not _valid(obs,i,source,t)
                        for obs,(i,_,t,_) in zip(rows,batch)):
                    raise ValueError("Worker evidence identity mismatch")
                stats["ocr_hits"]+=hits
                stats["ocr_misses"]+=misses
                if memo:
                    stats["template_hits"]+=memo[0]
                    stats["template_misses"]+=memo[1]
                    for k,value in memo[2].items():
                        stats[k]+=value
            except Exception as exc:
                fallback(exc)
        for pos,(index,frame,stamp,names) in enumerate(batch):
            with frame:
                if pool is None:
                    if isinstance(frame,BGRFrame):
                        frame=frame.pil()
                    obs=reader.read(frame,f"live:{index}",source,stamp)
                    if not _valid(obs,index,source,stamp):
                        raise ValueError("Observation and recorded frame evidence disagree.")
                    stats["serial"]+=1
                    canvas=None
                else:
                    obs=rows[pos]
                    stats["parallel"]+=1
                    canvas=pixels[index%capacity]
                item=(index,frame,names,obs)
                yield (*item,canvas) if with_canvas else item
        queue.popleft()

    try:
        if n>1:
            try:
                pool,pixels=_open(n,capacity,reader)
            except Exception as exc:
                fallback(exc)
        for expected,(item,entry) in enumerate(zip_longest(frames,evidence)):
            if item is None:
                raise ValueError("Frame evidence is longer than the recording.")
            index,offset,frame,_,_=item
            try:
                if (entry is None or index!=expected or expected>=total
                        or offset!=expected*500_000_000 or frame.size!=H5_ENCODED_SIZE):
                    raise ValueError("Decoded frame and capture evidence disagree.")
                stamp,names=entry
                pending.append((index,frame,stamp,names))
            except BaseException:
                frame.close()
                raise
            if len(pending)==block_size or pool is None:
                dispatch()
                if len(queue)>=ahead or pool is None:
                    yield from take()
        if pending:
            dispatch()
        while queue:
            yield from take()
        if stats["parallel"]+stats["serial"]!=total:
            raise ValueError("Insufficient decoded frames.")
    finally:
        for batch,_ in queue:
            for _,image,_,_ in batch:
                image.close()
        for _,image,_,_ in pending:
            image.close()
        if pool is not None:
            pool.shutdown(wait=True,cancel_futures=True)
