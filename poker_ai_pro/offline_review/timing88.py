"""Bounded desktop frame statistics. The endpoint is Tk idle, not advice or scanout."""
from collections import deque
import json
from math import ceil, isfinite
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile


WINDOW = 120
_MONITOR = ("queue_skipped", "stale", "gaps", "worker_gaps", "clock_errors")
_COUNTERS = ("frames", "displayed", "timed_out", "superseded", "invalid", *_MONITOR)
_METRICS = ("capture_ms", "normalize_ms", "fast_scan_ms", "capture_queue_ms", "vision_ms", "widgets_ms",
            "capture_to_widgets_ms", "processing_ms", "interval_ms", "worker_max_interval_ms")


def _integer(n):
    return type(n) is int and n >= 0


def _stats(rows, key):
    values = sorted(row[key] for row in rows if row.get(key) is not None)
    n = len(values)
    if not n:
        return dict(n=0, p50_ms=None, p95_ms=None, max_ms=None)
    return dict(n=n, p50_ms=round(median(values), 3), p95_ms=round(values[ceil(.95*n)-1], 3),
                max_ms=round(values[-1], 3))


def _timings(phases, previous, timeout_ns, timed_out):
    if phases["clock"] != "perf_counter_ns" or phases["endpoint"] != "frame_widgets_idle":
        raise ValueError("Wrong endpoint or clock")
    start, shot = phases["capture_ns"], phases["snapshot_ns"]
    widgets, end = phases["widgets_start_ns"], phases["widgets_ns"]
    capture = phases.get("capture84") or {}
    audit = phases.get("integrity87") or {}
    ready, polled = capture.get("ready_ns", shot), capture.get("polled_ns", shot)
    normalized = capture.get("normalized_ns", ready)
    stamps = (start, shot, normalized, ready, polled, widgets, end)
    if (not all(_integer(t) for t in stamps) or list(stamps) != sorted(stamps)
            or previous is not None and start <= previous
            or capture.get("capture_ns", start) != start or capture.get("snapshot_ns", shot) != shot
            or audit.get("capture_ns", start) != start):
        raise ValueError("Non-monotonic or mismatched frame")
    vision = phases.get("vision_ms")
    if vision is not None and (type(vision) not in (int, float) or not isfinite(vision)
                               or not 0 <= vision <= (widgets-polled)/1e6):
        raise ValueError("Invalid recognition duration")
    interval = start-previous if previous is not None else None
    if interval is not None and audit.get("interval_ns", interval) != interval:
        raise ValueError("Inconsistent frame interval")
    worker = audit.get("worker_max_interval_ns", capture.get("worker_max_interval_ns"))
    if worker is not None and (not _integer(worker) or not worker):
        raise ValueError("Invalid worker interval")
    expired = timed_out or end-start >= timeout_ns
    # Neither expiry nor a newer, conflicting image counts as a successful display.
    status = "timed_out" if expired else "superseded" if phases.get("superseded90") else "displayed"
    return dict(status=status, capture_ms=(shot-start)/1e6,
                normalize_ms=(normalized-shot)/1e6 if "ready_ns" in capture else None,
                fast_scan_ms=(ready-normalized)/1e6 if "normalized_ns" in capture else None,
                capture_queue_ms=(polled-ready)/1e6 if "polled_ns" in capture else None,
                vision_ms=vision, widgets_ms=(end-widgets)/1e6 if status == "displayed" else None,
                capture_to_widgets_ms=(end-start)/1e6 if status == "displayed" else None,
                processing_ms=(end-start)/1e6, interval_ms=None if interval is None else interval/1e6,
                worker_max_interval_ms=None if worker is None else worker/1e6)


class CaptureTimings:
    """One instance per recording. Store numbers only, never payloads or image references."""

    def __init__(self, window=WINDOW, timeout_ns=2_000_000_000):
        if not _integer(window) or not window or not _integer(timeout_ns) or not timeout_ns:
            raise ValueError("Window and timeout must be positive integers")
        self.rows = deque(maxlen=window)
        self.totals = dict.fromkeys(_COUNTERS, 0)
        self.previous = None
        self.timeout_ns = timeout_ns

    def record(self, phases, *, timed_out=False):
        """Consume one latency80.completed result. Ignore video playback and demo samples."""
        if not isinstance(phases, dict) or phases.get("source") != "capture":
            return
        try:
            row = _timings(phases, self.previous, self.timeout_ns, timed_out)
            self.previous = phases["capture_ns"]
        except (TypeError, ValueError, KeyError, AttributeError, OverflowError):
            row = dict(status="invalid")
            self.previous = None
        audit = phases.get("integrity87")
        capture = phases.get("capture84")
        audit = audit if isinstance(audit, dict) else {}
        capture = capture if isinstance(capture, dict) else {}
        # integrity87 includes queue replacements from earlier rejected polls.
        # Never add capture84.queue_skipped again for that same accepted frame.
        counts = dict.fromkeys(_COUNTERS, 0)
        counts["frames"] = counts[row["status"]] = 1
        skipped = audit.get("queue_skipped", capture.get("queue_skipped", 0))
        stale = audit.get("stale_skipped", 0)
        counts["queue_skipped"] = skipped if _integer(skipped) else 0
        counts["stale"] = stale if _integer(stale) else 0
        counts["clock_errors"] = int(bool(audit.get("clock_error")))
        for key, duration, flag in (("gaps", "interval_ms", "gap"),
                                    ("worker_gaps", "worker_max_interval_ms", "worker_gap")):
            counts[key] = int(bool(audit.get(flag, (row.get(duration) or 0) >= self.timeout_ns/1e6)))
        # One accepted frame can include multiple earlier clock rejections.
        if isinstance(audit.get("counts"), dict):
            for key in _MONITOR:
                n = audit["counts"].get(key)
                if _integer(n):
                    counts[key] = max(counts[key], n-self.totals[key])
        for key, n in counts.items():
            self.totals[key] += n
        self.rows.append(dict(row, counts=counts))

    def snapshot(self, counts=None):
        """Include trailing stale polls from the monitor, even without another good frame."""
        totals = self.totals.copy()
        latest = self.rows[-1]["status"] if self.rows else "empty"
        if self.rows and self.rows[-1]["counts"]["clock_errors"] and latest == "displayed":
            latest = "clock_error"
        if isinstance(counts, dict):
            for key in _MONITOR:
                n = counts.get(key)
                if _integer(n) and n > totals[key]:
                    totals[key] = n
                    if key in ("stale", "clock_errors"):
                        latest = "clock_error" if key == "clock_errors" else "stale_before_vision"
        window = {k: sum(row["counts"][k] for row in self.rows) for k in _COUNTERS}
        return dict(clock="perf_counter_ns", endpoint="frame_widgets_idle", limit=self.rows.maxlen,
                    timeout_ms=self.timeout_ns/1e6, latest=latest, totals=totals, window=window,
                    metrics={k: _stats(self.rows, k) for k in _METRICS})

    def summary(self, counts=None):
        report = self.snapshot(counts)
        def pair(key):
            sample = report["metrics"][key]
            return f'{sample["p50_ms"]:.1f}/{sample["p95_ms"]:.1f}' if sample["n"] else "暂无"

        window, total = report["window"], report["totals"]
        latest = dict(empty="暂无", displayed="控件已更新", timed_out="超时清屏", invalid="计时异常",
                      superseded="新帧变化清屏", stale_before_vision="过期跳过", clock_error="时基异常")[report["latest"]]
        return (f'最近 {window["frames"]} 帧 · 中位数/P95（毫秒） · 采集 {pair("capture_ms")} · '
                f'快检 {pair("fast_scan_ms")} · 识别 {pair("vision_ms")} · 读图间隔 {pair("interval_ms")}\n'
                f'采集至画面控件更新 {pair("capture_to_widgets_ms")}（{window["displayed"]} 帧） · '
                f'含超时处理 {pair("processing_ms")}\n'
                f'本次 {total["frames"]} 帧 · 超时 {total["timed_out"]} · 队列跳过 {total["queue_skipped"]} · '
                f'新帧变化清屏 {total["superseded"]} · 过期跳过 {total["stale"]} · 计时异常 {total["invalid"]} · 最近一次{latest}')

    def save(self, directory, counts=None, advice=None):
        """Write one independent report at stop. Failure must not stop the archive."""
        temp = None
        try:
            target = Path(directory)/"timing88.json"
            payload = dict(version=88, frames=self.snapshot(counts), advice=advice)
            body = json.dumps(payload, allow_nan=False, ensure_ascii=False, indent=2)
            with NamedTemporaryFile("w", dir=directory, prefix=".timing88-", suffix=".tmp",
                                    encoding="utf-8", delete=False) as stream:
                temp = Path(stream.name)
                stream.write(body+"\n")
            temp.replace(target)
            return None
        except (OSError, ValueError, TypeError, OverflowError, RecursionError) as exc:
            return f"耗时汇总保存失败（{type(exc).__name__}）"
        finally:
            if temp is not None:
                try:
                    temp.unlink(missing_ok=True)
                except OSError:
                    pass
