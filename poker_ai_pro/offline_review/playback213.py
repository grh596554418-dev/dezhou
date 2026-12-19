"""Lossless VFR viewing copy for the sealed, single-track OpenCV mp4v recorder.

Only the trailing movie metadata is rewritten. No sample, chunk offset, frame
ordinal, archive manifest or evidence timestamp changes in the source.
"""
from itertools import groupby
import json
from pathlib import Path
from statistics import median_low
from struct import pack, pack_into, unpack_from
from uuid import uuid4

from . import archive82

MOVIE = "按实际时间回放.mp4"
NOTE = "按实际时间回放说明.txt"
SECOND = 1_000_000_000


def _need(test):
    if not test:
        raise ValueError("录像结构或帧数不符合单轨 mp4v 录制格式")


def _trailer(source):
    """Accept only a trailing moov so the media offsets never need rebasing."""
    size = source.seek(0, 2)
    offset = 0
    media = False
    while offset + 8 <= size:
        source.seek(offset)
        length, kind = unpack_from(">I4s", source.read(8))
        header = 8
        if length == 1:
            length, = unpack_from(">Q", source.read(8))
            header = 16
        _need(header <= length <= size-offset)
        if kind == b"moov":
            _need(media and header == 8 and offset+length == size and length <= 64*1024*1024)
            source.seek(offset)
            return offset, bytearray(source.read(length))
        _need(kind in (b"ftyp",b"free",b"mdat"))
        media |= kind == b"mdat"
        offset += length
    raise ValueError("缺少已封存的影片信息")


def _boxes(data):
    boxes = {}
    containers = (b"moov",b"trak",b"edts",b"mdia",b"minf",b"stbl")

    def parse(pos, end):
        while pos < end:
            _need(pos+8 <= end)
            length, name = unpack_from(">I4s",data,pos)
            _need(8 <= length <= end-pos and name not in boxes and name not in (b"ctts", b"mvex"))
            boxes[name] = (pos,length)
            if name in containers:
                parse(pos+8, pos+length)
            pos += length
    parse(0,len(data))
    return boxes


def _retime(data, stamps):
    boxes = _boxes(data)
    def at(kind, minimum):
        pos, size = boxes[kind]
        _need(size >= minimum and data[pos+8] == 0)
        return pos

    movie, track, media = at(b"mvhd",28),at(b"tkhd",32),at(b"mdhd",28)
    hdlr, desc = at(b"hdlr",20),at(b"stsd",24)
    _need(data[hdlr+16:hdlr+20] == b"vide" and data[desc+20:desc+24] == b"mp4v")
    sample_count, = unpack_from(">I",data,at(b"stsz",20)+16)
    timing = at(b"stts",24)
    entries,count,step = unpack_from(">III",data,timing+12)
    _need(entries == 1 and count == sample_count == len(stamps) and count > 0 and step > 0)
    _need(boxes[b"stts"][1] == 24)
    movie_scale, = unpack_from(">I",data,movie+20)
    scale, = unpack_from(">I",data,media+20)
    _need(movie_scale > 0 and scale > 0)

    # Round absolute offsets, not individual gaps. Quantization error never accumulates.
    pts = [((t-stamps[0])*scale + SECOND//2)//SECOND for t in stamps]
    deltas = [b-a for a,b in zip(pts,pts[1:])]
    _need(all(n>0 for n in deltas))
    # The camera records frame starts, not a stop timestamp. Keep the final
    # frame for at most half a percent of the measured span (one tick minimum).
    tail = min(median_low(deltas),max(1,pts[-1]//200)) if deltas else step
    duration = pts[-1]+tail
    ticks = (duration*movie_scale+scale//2)//scale
    _need(0 < duration < 2**32 and 0 < ticks < 2**32)
    pack_into(">I",data,media+24,duration)
    pack_into(">I",data,movie+24,ticks)
    pack_into(">I",data,track+28,ticks)
    if b"elst" in boxes:
        edit = at(b"elst",28)
        n,_,start,rate = unpack_from(">IIII",data,edit+12)
        _need(n == 1 and start == 0 and rate == 65536)
        pack_into(">I",data,edit+16,ticks)

    deltas.append(tail)
    runs = b"".join(pack(">II",sum(1 for _ in group),delta) for delta,group in groupby(deltas))
    replacement = pack(">I4sII",16+len(runs),b"stts",0,len(runs)//8)+runs
    for key in (b"moov",b"trak",b"mdia",b"minf",b"stbl"):
        pos, size = boxes[key]
        _need(pos < timing < pos+size)
        pack_into(">I",data,pos,size+len(replacement)-24)
    data[timing:timing+24] = replacement
    return duration/scale, tail/scale


def export(video, folder=None):
    """Called after stop on the existing background worker, never in capture()."""
    video = Path(video)
    folder = Path(folder) if folder is not None else video.parent
    target = folder/MOVIE
    state = json.loads(archive82.state_path(video).read_bytes())
    archive82.verify_files(video,state)
    stamps = [ts for ts,_ in archive82.read_evidence(video,state)]
    gaps = [(i,(a-stamps[0])/SECOND,(b-a)/SECOND) for i,(a,b) in enumerate(zip(stamps,stamps[1:]))
            if b-a >= 2*SECOND]
    temp = target.with_name(f".playback213-{uuid4().hex}.tmp")
    try:
        with video.open("rb") as source:
            remaining, data = _trailer(source)
            seconds, tail = _retime(data,stamps)
            source.seek(0)
            with temp.open("xb") as out:
                while remaining:
                    chunk = source.read(min(remaining,1024*1024))
                    _need(chunk)
                    out.write(chunk)
                    remaining -= len(chunk)
                out.write(data)
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)
    span=(stamps[-1]-stamps[0])/SECOND
    lines = [f"{MOVIE} 供观看。复核与入库仍使用原始 video.mp4 和 frames.jsonl。",
             f"共 {len(stamps)} 帧，首末帧间隔 {span:.3f} 秒，末帧展示 {tail:.3f} 秒，回放时长 {seconds:.3f} 秒。",
             "采集间隔按原时间保留。间隔中播放器停留在上一帧，期间的动作无法从本片确认。",
             f"以下列出全部不少于 2 秒的采集间隔，共 {len(gaps)} 处。原片帧号从 0 开始。"]
    lines.extend(f"第 {i} 帧后，从 {at:.3f} 秒起，间隔 {gap:.3f} 秒。" for i,at,gap in gaps)
    (folder/NOTE).write_text("\n".join(lines)+"\n",encoding="utf-8-sig")
    return dict(frames=len(stamps),span=span,duration=seconds,tail=tail,gaps=len(gaps))


def after_stop(video):
    """Viewing-copy failures must not block evidence verification or archive."""
    try:
        return export(video)
    except Exception as exc:
        try:
            Path(video).with_name(NOTE).write_text(
                f"未完成按实际时间回放的导出。请以原始录像及封存校验结果为准。\n{type(exc).__name__}  {exc}\n",
                encoding="utf-8-sig")
        except OSError:
            pass
        return None
