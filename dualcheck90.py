"""Headless, finite MP4-backed comparison of Panel.advance with and without the fast channel.

Use python -B -X utf8 dualcheck90.py ROOT [REPORT.json]. The 100 ms source pacing is
synthetic. This measures recognition and polling, not desktop hardware or Tk painting.
"""
from pathlib import Path
from statistics import median
from threading import Event
from time import perf_counter_ns, sleep
from types import SimpleNamespace
from unittest.mock import Mock, patch
import json
import sys

from poker_ai_pro.offline_review import capture84, panel
from poker_ai_pro.roi85 import CACHE
from replay60 import cv2, H5_831, H5_ENCODED_SIZE, paths, ReplayVision, StateTracker


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def read_shots(root, label, start, stop):
    path, meta, _ = paths(root, label)
    stream = cv2.VideoCapture(str(path))
    shots = []
    try:
        require(stream.set(cv2.CAP_PROP_POS_FRAMES, start), "seek failed")
        for i in range(start, stop):
            ok, frame = stream.read()
            require(ok and int(stream.get(cv2.CAP_PROP_POS_FRAMES)) == i+1, "source index mismatch")
            require(frame.shape == (*H5_ENCODED_SIZE[::-1], 3), "unexpected source size")
            require(meta[i]["capture_ns"] > meta[i-1]["capture_ns"], "source time mismatch")
            shots.append(SimpleNamespace(size=H5_ENCODED_SIZE, rgb=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).tobytes()))
    finally:
        stream.release()
    return shots


class Source:
    """Supply only the requested frames. At EOF let stop_capture wake up the last grab."""
    def __init__(self, shots, case):
        self.shots, self.case = shots, case
        self.entered, self.release, self.stop = Event(), Event(), Event()
        self.index, self.closed = 0, False

    def grab(self, region):
        if self.index == len(self.shots):
            require(self.stop.wait(20), "capture worker did not stop")
            return None
        if self.case and self.index == 1:
            require(self.entered.wait(8), "slow job never started")
        shot = self.shots[self.index]
        self.index += 1
        return shot

    def close(self):
        self.closed = True


class Capture(capture84.DesktopCapture):
    def _publish(self, frame, timing):
        self.images.append(frame)
        super()._publish(frame, timing)
        self.stamps.append(timing["capture_ns"])


def closed(image):
    try:
        image.getpixel((0, 0))
        return False
    except ValueError:
        return True


def simulate(shots, dual, case=None):
    # Both modes get the same pixels, a clean local ROI cache, and real capture,
    # recognition, state tracker, expiration and invalidation methods.
    CACHE.clear()
    source = Source(shots, case)
    rect = (0, 0, *H5_ENCODED_SIZE)
    camera = Capture(lambda: rect, interval_ms=100, capacity=1, fast_scan=dual)
    camera.images, camera.stamps = [], []

    class Vision(ReplayVision):
        def read(self, *args, **kwargs):
            if case and not source.entered.is_set():
                source.entered.set()
                require(source.release.wait(8), "slow job not released")
            return super().read(*args, **kwargs)

    view = panel.Panel.__new__(panel.Panel)
    view.args = SimpleNamespace(ldplayer=False, desktop=rect, demo=False)
    view.desktop = view.playing = True
    view.async_vision, view.reader90, view.fast_clear_seq = dual, None, -1
    view.capture_worker = camera
    view.capture_stats = view.capture_last_ns = view.capture_integrity = None
    view.capture_expired = view.active = 0
    view.expiry_timer = view.latest = view.review_input = view.g54_input = view.training_frame = None
    view.g54 = view.training_advice = view.recording = view.recording_health = view.archive = None
    view.root, view.footer, view.stage, view.header, view.preview = [Mock() for _ in range(5)]
    view.stage.winfo_height.return_value = 500
    view.identities = SimpleNamespace(rows=lambda: ())
    view.update_identities = lambda obs: obs
    view.clear_training = view.show_opponent = view.clear_wager = Mock()
    view.vision = Vision(H5_831, None, None, rect, read_table_id=False, nickname_ocr=False)
    view.tracker = StateTracker(require_table_id=False, game="classic-squid", ante=3)
    view.observed_route = panel.ObservedRoute()
    view.latency, writes, requests, costs = [], [], [], []

    def write(payload):
        if "probe_ns" in payload["status"]:
            writes.append(payload["status"]["probe_ns"])

    def payload(obs, *_):
        return {"status": {"probe_ns": obs.capture_ns}, "table_readings": {"seats": []}}

    view.write = write
    view.live_recommendation = lambda _, obs, state: requests.append(obs.capture_ns)
    if case == "change":
        view.latest = {"status": {"probe_ns": -1}}
    with patch.object(capture84, "_open_mss", return_value=source), \
            patch.object(panel.ImageTk, "PhotoImage", return_value=None), patch.object(panel, "panel_payload", payload):
        camera.start()
        try:
            deadline = perf_counter_ns() + 20_000_000_000
            while True:
                tick = perf_counter_ns()
                require(tick < deadline, "panel failed to drain")
                result = view.advance()
                require(result is not False, "panel failed to read")
                now = perf_counter_ns()
                costs.append((now-tick)/1e6)
                stats = camera.stats()
                busy = view.reader90 is not None and view.reader90.busy
                if case and source.entered.is_set() and not source.release.is_set():
                    if case == "shutdown" and stats["queued"]:
                        require(busy, "reader not busy at shutdown")
                        break
                    if case == "change" and view.fast_clear_seq >= 1:
                        require(view.latest is None and busy, "old display survived fast invalidation")
                        source.release.set()
                    if case == "timeout" and now-view.capture_last_ns >= panel.LIVE_FRAME_NS:
                        source.release.set()
                if stats["captured"] == len(shots) and not stats["queued"] and not busy:
                    break
                sleep(.001 if result else .015)
        finally:
            reader = view.reader90
            view.stop_capture()
            source.stop.set()
            source.release.set()
            require(camera.wait_closed(5) and source.closed, "capture leaked")
            require(reader is None or reader.wait_closed(8), "reader leaked")
            require(all(closed(im) for im in camera.images), "unreleased PIL image")

    stats = camera.stats()
    stamps = camera.stamps
    require(stats["captured"] == len(stamps) == len(shots) == stats["delivered"]+stats["dropped"]
            and not stats["queued"] and not stats["error"], "capture accounting mismatch")
    if dual:
        require(stats["fast_scans"] == len(shots), "fast channel missed a frame")
    rows = view.latency
    seqs = [r["latency80"]["capture84"]["seq"] for r in rows]
    require(seqs == sorted(set(seqs)), "out of order full reads")
    if case == "shutdown":
        require(not rows and not writes and not requests and stats["dropped"] == 1, "late callback after stop")
    else:
        require(len(rows)+view.capture_expired == stats["delivered"], "full job missing")
    if case in ("change", "timeout"):
        reason = "superseded_by_fast_read" if case == "change" else "expired_or_stale_frame"
        require(rows[0]["reason"] == reason and stamps[0] not in requests and stamps[0] not in writes,
                "old result escaped the panel gate")
        if case == "change":
            require(stamps[-1] in writes and stamps[-1] in requests, "fresh result not restored")
    elapsed = (now-stamps[0])/1e9
    visible = sum(row["reason"] == "live_capture" for row in rows)
    if not case and len(shots) > 1:
        require(visible > 0 and writes, "all visible states were suppressed")
    hz = (len(shots)-1)*1e9/(stamps[-1]-stamps[0]) if len(shots)>1 else None
    return dict(captured=len(shots), full_reads=len(rows), dropped=stats["dropped"], expired=view.capture_expired,
                fast_scans=stats.get("fast_scans"), fast_valid=stats.get("fast_valid"),
                fast_clears=stats.get("fast_clears"), superseded=sum(row["reason"]=="superseded_by_fast_read" for row in rows),
                stale=sum(row["reason"]=="expired_or_stale_frame" for row in rows), fresh=visible,
                elapsed_s=round(elapsed, 3), full_hz=round(len(rows)/elapsed, 2), fresh_hz=round(visible/elapsed, 2),
                fast_valid_hz=round(stats["fast_valid"]/elapsed, 2) if dual else None,
                capture_hz=round(hz, 2) if hz else None, fresh_fraction=round(visible/len(shots), 3),
                active_fast_valid_hz=round(hz*stats["fast_valid"]/len(shots), 2) if dual and hz else None,
                initial_full_read_ms=round(rows[0]["frame_to_display_ms"], 2) if rows else None,
                poll_max_ms=round(max(costs), 2), poll_median_ms=round(median(costs), 2),
                released_images=len(camera.images), workers_closed=True)


def run(root):
    cv2.setNumThreads(1)
    # Load both the full and the fast template banks on a disjoint frame. The
    # first read and the one-frame drain are reported separately from the pairs.
    cold = simulate(read_shots(root, "a", 297, 298), True)
    windows = {}
    for label, start, stop in [("a", 300, 316), ("b", 122, 142)]:
        shots = read_shots(root, label, start, stop)
        modes = [("single", False), ("dual", True)]
        if label == "b":
            modes.reverse()
        windows[f"{label.upper()}{start}-{stop-1}"] = {k: simulate(shots, dual) for k, dual in modes}
    # B132 and B133 are adjacent frames with a real change in action and price.
    checks = {case: simulate(shots[10:11 if case=="timeout" else 12], True, case)
              for case in ("change", "timeout", "shutdown")}
    return dict(source="verified MP4 frames, simulated 100 ms MSS, headless UI, no advice computation",
                rates="counts / seconds from first grab to final poll including drain, capture_hz by grab intervals",
                active_rates="grab frequency times valid fast-scan fraction, excluding drain",
                cold_A297=cold, windows=windows, slow_reader=checks)


if __name__ == "__main__":
    report = json.dumps(run(Path(sys.argv[1])), ensure_ascii=False, indent=2)
    if len(sys.argv)>2:
        Path(sys.argv[2]).write_text(report+"\n", encoding="utf-8")
    print(report)
