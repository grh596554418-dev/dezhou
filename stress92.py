"""Offline two-channel replay and bounded shutdown / memory probes.

python -B -X utf8 stress92.py ROOT report.json --seconds 30 [--accelerated]
The replay source never opens a desktop device. --seconds sets the sustained
loop duration, in addition to the individual fault and restart tests.
"""
import argparse
from collections import Counter, deque
import ctypes
from hashlib import file_digest
from itertools import islice
import json
from math import isfinite
from pathlib import Path
from random import Random
import sys
import threading
from time import perf_counter, sleep
from types import SimpleNamespace
from unittest.mock import patch
from weakref import WeakValueDictionary

import cv2

from poker_ai_pro.calibration import H5_831, H5_ENCODED_SIZE
from poker_ai_pro.offline_review import capture84
from poker_ai_pro.offline_review.reader90 import Reader90
from poker_ai_pro.replay_cues import ReplayVision
from poker_ai_pro.roi85 import CACHE

RECT = (0, 0, *H5_ENCODED_SIZE)


def require(test, reason):
    if not test:
        raise RuntimeError(reason)


def memory_bytes():
    if sys.platform == "win32":
        class Counters(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_uint32), ("faults", ctypes.c_uint32),
                        ("peak", ctypes.c_size_t), ("rss", ctypes.c_size_t),
                        ("remaining", ctypes.c_size_t*6)]
        data = Counters()
        data.cb = ctypes.sizeof(data)
        if not ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1), ctypes.byref(data), data.cb):
            raise ctypes.WinError()
        return data.rss
    if sys.platform == "linux":
        import os
        return int(Path("/proc/self/statm").read_text().split()[1])*os.sysconf("SC_PAGE_SIZE")
    import psutil
    return psutil.Process().memory_info().rss


def snapshot():
    cache = CACHE.stats()
    require(cache["entries"] <= cache["max_entries"] and cache["pixel_bytes"] <= cache["max_bytes"],
            "ROI cache grew beyond its limits")
    return dict(rss_mib=round(memory_bytes()/2**20, 3), python_threads=threading.active_count(),
                cache_entries=cache["entries"], cache_bytes=cache["pixel_bytes"])


def decode(root, label, start, count):
    folder, = (root/"poker_ai_pro_reports").glob("*v47_final_"+label)
    path = root/"live_recordings"/folder.name.split("_full")[0]/"video.mp4"
    with (folder/"frames.jsonl").open("rb") as stream:
        rows = list(map(json.loads, islice(stream, start, start+count)))
    with path.open("rb") as stream:
        checksum = file_digest(stream, "sha256").hexdigest()
    require(len(rows) == count and all(row["source_sha256"] == checksum for row in rows), "source mismatch")
    cap = cv2.VideoCapture(str(path))
    shots = []
    try:
        require(cap.set(cv2.CAP_PROP_POS_FRAMES, start), "cannot seek source video")
        for i, row in enumerate(rows, start):
            ok, frame = cap.read()
            require(ok and cap.get(cv2.CAP_PROP_POS_FRAMES) == i+1 and frame.shape == (*H5_ENCODED_SIZE[::-1], 3),
                    "unexpected source index or dimensions")
            stamp = row["capture_ns"]
            require(not shots or stamp > shots[-1].stamp, "invalid source timestamps")
            shots.append(SimpleNamespace(size=H5_ENCODED_SIZE, stamp=stamp, frame=f"{label}{i}",
                                         rgb=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).tobytes()))
    finally:
        cap.release()
    return shots


class Feed:
    """Pace before DesktopCapture takes its grab-start stamp. Never synthesize a clock."""
    def __init__(self, shots, delays, duration=0):
        self.shots, self.delays, self.duration = shots, delays, duration
        self.done, self.stop = threading.Event(), threading.Event()
        self.count = 0
        self.first = self.last = None
        self.closed = False

    def region(self):
        if self.count:
            finished = (perf_counter()-self.first >= self.duration if self.duration else self.count == len(self.shots))
            if finished:
                self.done.set()
                require(self.stop.wait(30), "source did not receive stop")
            else:
                self.stop.wait(max(0., self.last+self.delays[self.count % len(self.shots)]-perf_counter()))
        return RECT

    def grab(self, region):
        self.last = perf_counter()
        if self.first is None:
            self.first = self.last
        shot = self.shots[self.count % len(self.shots)]
        self.count += 1
        return shot

    def close(self):
        self.closed = True


class TracedCapture(capture84.DesktopCapture):
    def __init__(self, feed):
        super().__init__(feed.region, interval_ms=1, fast_scan=True)
        self.pixels = WeakValueDictionary()
        self.max_pending = 0
        self.states, self.delays = Counter(), Counter()
        self.last_stamp = None
        self.max_interval = 0
        self.first_frozen_ms = None

    def _publish(self, frame, timing):
        self.pixels[id(frame)] = frame
        super()._publish(frame, timing)
        if "fast90" not in timing:
            return
        seq, stamp = timing["seq"], timing["capture_ns"]
        fast, freeze = timing["fast90"], timing["freeze92"]
        require(fast["seq"] == seq and fast["capture_ns"] == stamp and fast["freeze92"] == freeze,
                "fast channel reference mismatch")
        if self.last_stamp is not None:
            dt = stamp-self.last_stamp
            require(dt > 0, "clock regression")
            self.max_interval = max(self.max_interval, dt)
            if dt >= 2_000_000_000:
                self.delays["gaps"] += 1
                require(fast["clear"], "capture gap did not revoke earlier frame")
        self.last_stamp = stamp
        self.states[freeze["status"]] += 1
        if freeze["gap"]:
            self.first_frozen_ms = freeze["still_ms"]
            require(fast["clear"] and freeze["blocked"] and freeze["gap_seq"] == seq, "missing freeze boundary")
        self.max_pending = max(self.max_pending, self.stats()["queued"])


def exercise(vision, shots, delays, *, duration=0, restart=False, stall=False):
    feed = Feed(shots, delays, duration)
    camera = TracedCapture(feed)
    reader = Reader90(vision)
    steps, samples = Counter(), deque(maxlen=120)
    peak = snapshot()
    baseline = peak.copy()
    previous = -1
    started = sample_due = perf_counter()
    deadline = started+(duration or sum(delays)+len(shots)*.3)+30
    with patch.object(capture84, "_open_mss", return_value=feed):
        reader.start()
        camera.start()
        try:
            while True:
                now = perf_counter()
                require(now < deadline, "workers failed to drain")
                if now >= sample_due:
                    info = snapshot()
                    samples.append(dict(seconds=round(now-started, 3), **info))
                    peak = {k: max(v, info[k]) for k, v in peak.items()}
                    sample_due = now+1
                camera.latest_notice()  # Propagate capture errors even while OCR is busy.
                if reader.busy:
                    result = reader.poll()
                    if result:
                        item, timing, obs = result
                        item[2].close()
                        notice = camera.latest_notice()
                        seq = timing["seq"]
                        require(previous < seq <= notice["seq"] and obs.capture_ns == timing["capture_ns"],
                                "out of order full reads")
                        previous = seq
                        steps["full"] += 1
                        if seq < notice["last_clear_seq"] or notice["freeze92"]["blocked"]:
                            steps["superseded"] += 1
                        elif timing["reader_polled_ns"]-timing["capture_ns"] >= 2_000_000_000:
                            steps["expired"] += 1
                        else:
                            steps["current"] += 1
                else:
                    item = camera.poll()
                    if item:
                        canvas = camera.take_canonical()
                        timing = camera.last_timing
                        require(canvas is not None and not canvas.flags.writeable, "missing canonical canvas")
                        if timing["freeze92"]["blocked"]:
                            item[2].close()
                            steps["blocked"] += 1
                        else:
                            reader.submit(item, timing, canvas)
                            steps["submitted"] += 1
                            if restart:
                                break
                            if stall and steps["submitted"] == 1:
                                # The consumer deliberately skips multiple camera ticks.
                                sleep(.45)
                    elif feed.done.is_set() and not camera.stats()["queued"]:
                        break
                sleep(.002)
        finally:
            camera.close()
            feed.stop.set()
            reader.close()
            stopped, drained = camera.wait_closed(8), reader.wait_closed(15)
            require(stopped and drained and feed.closed and not reader.busy, "worker not released")
    elapsed = perf_counter()-started
    stats = camera.stats()
    require(not stats["error"] and not stats["queued"] and camera.max_pending <= 1, "queue failure")
    require(stats["captured"] == stats["delivered"]+stats["dropped"]
            and stats["delivered"] == steps["submitted"]+steps["blocked"], "frame accounting failure")
    if not restart:
        require(stats["captured"] == stats["fast_scans"] == feed.count
                and steps["submitted"] == steps["full"] and steps["current"], "incomplete replay")
    require(reader.poll() is None and camera.poll() is None, "late result after shutdown")
    for image in list(camera.pixels.values()):
        try:
            image.getpixel((0, 0))
        except ValueError:
            continue
        raise RuntimeError("unreleased source image")
    after = snapshot()
    return dict(wall_seconds=round(elapsed, 3), stats=stats, reads=steps, states=camera.states,
                full_hz=round(steps["full"]/elapsed, 2), current_hz=round(steps["current"]/elapsed, 2),
                gap_count=camera.delays["gaps"], max_interval_ms=round(camera.max_interval/1e6, 2),
                freeze_after_ms=camera.first_frozen_ms, peak_queued=camera.max_pending, closed=True,
                baseline=baseline, peak_sample=peak, after=after, samples=list(samples),
                rss_delta_mib=round(after["rss_mib"]-baseline["rss_mib"], 3))


def run(root, seconds=30., accelerated=False, restarts=3, seed=92):
    require(isfinite(seconds) and seconds > 0 and restarts > 0, "positive duration and restart count required")
    cv2.setNumThreads(1)
    a, b = decode(root, "a", 300, 9), decode(root, "b", 129, 9)
    require(len({x.rgb for x in b[2:6]}) == 4, "freeze probe requires different source images")
    vision = ReplayVision(H5_831, None, None, RECT, read_table_id=False, nickname_ocr=False)
    require(vision.ocr_available, "numeric OCR unavailable")
    CACHE.clear()
    rng = Random(seed)
    factor = 10 if accelerated else 1
    runs = {}
    for name, shots, speed in (("normal", a, 1), ("double", b, 2)):
        waits = [0.]+[(y.stamp-x.stamp)/1e9/(speed*factor) for x, y in zip(shots, shots[1:])]
        runs[name] = dict(exercise(vision, shots, waits), requested_ms=[round(t*1000, 2) for t in waits])
    jitter = [rng.uniform(.02, .36)/factor for _ in a]
    runs["jitter"] = dict(exercise(vision, a, jitter), requested_ms=[round(t*1000, 2) for t in jitter])
    dropped = b[:4]+b[7:]
    runs["dropped"] = dict(exercise(vision, dropped, [0., .05, .05, .05, 2.15, .1], stall=True),
                           omitted=[shot.frame for shot in b[4:7]])
    require(runs["dropped"]["gap_count"] and runs["dropped"]["stats"]["dropped"], "missing loss coverage")
    frozen = [b[2]]*83+[b[3], b[2], b[4], b[5], b[6]]
    runs["freeze"] = exercise(vision, frozen, [.1]*len(frozen))
    blocked = runs["freeze"]
    require(blocked["stats"]["freeze_events"] == blocked["stats"]["recovered_events"] == 1
            and blocked["freeze_after_ms"] >= 8000 and blocked["states"]["recovering"] >= 2,
            "freeze or two-change recovery missing")
    runs["restarts"] = [exercise(vision, b[:1], [0.], restart=True) for _ in range(restarts)]
    runs["sustained"] = exercise(vision, a+b, [.1/factor]*(len(a)+len(b)), duration=seconds)
    require(not any(t.name in ("desktop-capture84", "full-read90") for t in threading.enumerate()),
            "camera/reader thread leak")
    return dict(scope="Verified A300–308 and B129–137, simulated MSS source, real fast and full readers. "
                      "No Tk, strategy, desktop or database. RSS includes fixed predecoded frames. "
                      "RSS samples are observations, not proof against leakage.",
                rates="full/current rates include initial capture and final drain. Current is a freshness check only.",
                sampling="One-second samples, last 120 and observed maxima. Thread counts are Python only.",
                version=92, accelerated=accelerated, pacing_factor=factor, seed=seed, sustained_seconds=seconds,
                workers_closed=True, cache=CACHE.stats(), runs=runs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--seconds", type=float, default=30.)
    parser.add_argument("--accelerated", action="store_true")
    parser.add_argument("--restarts", type=int, default=3)
    parser.add_argument("--seed", type=int, default=92)
    args = parser.parse_args()
    require(args.report.suffix.lower() == ".json", "choose a separate JSON report")
    report = run(args.root, args.seconds, args.accelerated, args.restarts, args.seed)
    args.report.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({"workers_closed": report["workers_closed"], "sustained": report["runs"]["sustained"]["stats"]}))
