"""Exact numeric OCR memoization for a single sealed-recording worker only."""
from collections import OrderedDict
from functools import wraps
from hashlib import blake2b
from struct import Struct
import json
import multiprocessing
import os
from pathlib import Path
import re
import shutil
from threading import current_thread, main_thread

import numpy as np
import pytesseract


_worker = None
_CONFIG = re.compile(r"--psm [0-9]+ -c tessedit_char_whitelist=0123456789")


def _runtime():
    cmd = pytesseract.pytesseract.tesseract_cmd
    resolved = shutil.which(cmd)
    if not resolved:
        return None
    exe = Path(resolved).resolve()
    prefix = os.environ.get("TESSDATA_PREFIX")
    models = Path(prefix).resolve() if prefix else exe.parent / "tessdata"
    def stamp(path):
        s = path.stat()
        return str(path), s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns
    try:
        files = tuple(map(stamp,(exe,models/"eng.traineddata",models/"configs"/"tsv")))
    except OSError:
        return None
    env = tuple(sorted((k,v) for k,v in os.environ.items()
                       if k.startswith(("TESS","OMP_","LANG","LC_")) or k=="PATH"))
    return str(cmd), files, env, os.getcwd(), pytesseract.__version__


def _encode(value):
    return json.dumps(value,ensure_ascii=True,allow_nan=False,separators=(",",":")).encode("ascii")


# A ring belongs to one executor. No server, filenames, external handles or pickle
# payloads. Numeric OCR composites are usually 59 KiB or 248 KiB.
_HEADER = Struct("<II16s16s")
_BANKS = ((8,80<<10),(3,320<<10))
_STRIDE = sum(4+count*size for count,size in _BANKS)
_SHARDS = 8


def create_shared(ctx):
    """Called once in the archive parent. Pass the result through initargs."""
    try:
        return ctx.RawArray("B",_STRIDE*_SHARDS), tuple(ctx.Lock() for _ in range(_SHARDS))
    except Exception:
        return None


def _shared_access(shared,key,payload=None):
    """False means bypass, None means miss. Never hold a lock during OCR."""
    raw,locks = shared
    config,pixels = key
    fingerprint = blake2b(config,digest_size=16)
    fingerprint.update(pixels)
    digest = fingerprint.digest()
    shard = digest[0] % _SHARDS
    start = shard*_STRIDE
    key_size = len(config)+len(pixels)
    for count,size in _BANKS:
        if key_size+_HEADER.size+4096<=size:
            break
        start += 4+count*size
    else:
        return False
    if payload is not None and key_size+len(payload)+_HEADER.size>size:
        return False
    lock = locks[shard]
    if not lock.acquire(False):
        return False
    try:
        bank = memoryview(raw).cast("B")[start:start+4+count*size]
        if payload is not None:
            pos = bank[0]%count
            offset = 4+pos*size
            body = offset+_HEADER.size
            # Invalidate first. Publish the header only after the complete body.
            bank[offset:body] = bytes(_HEADER.size)
            for part in (config,pixels,payload):
                bank[body:body+len(part)] = part
                body += len(part)
            _HEADER.pack_into(bank,offset,len(config),len(payload),digest,
                              blake2b(payload,digest_size=16).digest())
            bank[0] = (pos+1)%count
            return True
        for offset in range(4,len(bank),size):
            n,m,tag,checksum = _HEADER.unpack_from(bank,offset)
            if tag!=digest or n!=len(config) or not 0<m<=size-key_size-_HEADER.size:
                continue
            body = offset+_HEADER.size
            if (bank[body:body+n]!=config or bank[body+n:body+key_size]!=pixels):
                continue
            value = bytes(bank[body+key_size:body+key_size+m])
            if blake2b(value,digest_size=16).digest()==checksum:
                return value
        return None
    finally:
        lock.release()


class _Memo:
    """One serial worker. Keep only immutable bytes, never recognition state."""
    def __init__(self, *, limit=8<<20, capacity=96, shared=None):
        self.limit, self.capacity = limit, capacity
        self.data = OrderedDict()
        self.hits = self.misses = self.used = self.failures = 0

        self.shared = shared
        self.shared_hits = self.shared_writes = self.shared_skips = 0

    def _remember(self,key,payload):
        size = sum(map(len,key))+len(payload)
        if size<=self.limit and self.capacity>0:
            self.data[key] = payload
            self.used += size
            while len(self.data)>self.capacity or self.used>self.limit:
                old,stored = self.data.popitem(last=False)
                self.used -= sum(map(len,old))+len(stored)

    def _exchange(self,key,payload=None):
        if self.shared is not None:
            try:
                result = _shared_access(self.shared,key,payload)
                if isinstance(result,bytes):
                    value = json.loads(result)
                    self._remember(key,result)
                    self.shared_hits += 1
                    return value
                if result is True:
                    self.shared_writes += 1
                elif result is False:
                    self.shared_skips += 1
            except Exception:
                # A shared ring is only an optimization. Continue locally.
                self.shared_skips += 1
                self.shared = None
        return None

    def _key(self, name, image, args, options):
        if (type(image) is not np.ndarray or image.ndim!=2 or image.dtype!=np.uint8
                or not 0<image.nbytes<=self.limit or args
                or options.keys()-{"timeout","config","output_type","lang"}
                or options.get("lang","eng")!="eng"
                or type(options.get("timeout")) not in (float,int)
                or not _CONFIG.fullmatch(options.get("config",""))
                or options.get("output_type","string")!=("dict" if name=="image_to_data" else "string")):
            return None
        runtime = _runtime()
        if runtime is None:
            return None
        return (_encode((name,image.shape,image.dtype.str,sorted(options.items()),runtime)),
                image.tobytes(order="C"))

    def wrap(self,name,fn):
        @wraps(fn)
        def read(image,*args,**kwargs):
            try:
                key = self._key(name,image,args,kwargs)
            except (TypeError,ValueError,OSError):
                key = None
            if key is not None and key in self.data:
                self.hits += 1
                self.data.move_to_end(key)
                return json.loads(self.data[key])
            if key is not None and self.shared is not None:
                value = self._exchange(key)
                if value is not None:
                    self.hits += 1
                    return value
            self.misses += 1
            try:
                value = fn(image,*args,**kwargs)
            except Exception:
                self.failures += 1
                raise
            if key is not None and type(value) is (dict if name=="image_to_data" else str):
                try:
                    payload = _encode(value)
                    if json.loads(payload)!=value:
                        return value
                except (TypeError,ValueError):
                    return value
                self._exchange(key,payload)
                self._remember(key,payload)
            return value
        return read


def install(shared=None):
    """Call from the archive spawn initializer after constructing ReplayVision."""
    global _worker
    if multiprocessing.parent_process() is None or current_thread() is not main_thread():
        raise RuntimeError("OCR cache requires an isolated recording worker")
    if _worker is None:
        _worker = _Memo(shared=shared)
        for name in ("image_to_data","image_to_string"):
            setattr(pytesseract,name,_worker.wrap(name,getattr(pytesseract,name)))


def check():
    """Even an OCR error swallowed by an inner reader invalidates this worker."""
    if _worker is not None and _worker.failures:
        raise RuntimeError("Recording worker OCR failed, retry serially")


def stats():
    if _worker is None:
        return {"enabled":False}
    return dict(enabled=True,hits=_worker.hits,misses=_worker.misses,failures=_worker.failures,
                shared_hits=_worker.shared_hits,shared_writes=_worker.shared_writes,
                shared_skips=_worker.shared_skips,entries=len(_worker.data),payload_bytes=_worker.used)

