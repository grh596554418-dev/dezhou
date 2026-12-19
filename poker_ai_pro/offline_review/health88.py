"""Training-widget timing for the current recording only, separate from image controls."""
from collections import deque
from math import ceil, isfinite
from statistics import median


class AdviceTimings:
    """One outcome per decision window. Refreshes and polls never add samples."""

    def __init__(self, window=120):
        self.samples = deque(maxlen=window)
        self.totals = dict(requested=0, displayed=0, unchanged=0, no_advice=0,
                           invalidated=0, pending=0, measured=0, unknown_origin=0)
        self.window = None

    def bind(self, window):
        if self.window is window:
            return
        self.clear()
        self.window = window
        self.totals["requested"] += 1
        self.totals["pending"] = 1

    def _close(self, outcome, elapsed=None):
        self.totals["pending"] = 0
        self.totals[outcome] += 1
        self.samples.append((outcome, elapsed))

    def clear(self):
        if self.totals["pending"]:
            self._close("invalidated")
        self.window = None

    def expire_request(self, request):
        if request is not None and (self.window is None or self.window.latest is not request):
            self.clear()
            self.totals["requested"] += 1
            self._close("invalidated")
        self.clear()

    def observe(self, decision, report):
        if not self.totals["pending"] or decision["status"] == "pending":
            return
        if decision["status"] == "expired":
            self._close("invalidated")
        elif decision["status"] != "ready" or not decision.get("actions"):
            self._close("no_advice")
        elif not report.get("widget_changed"):
            self._close("unchanged")
        else:
            first = self.window.first
            start, end = first.get("capture_ns"), report.get("widget_ns")
            elapsed = None
            if (first.get("source") == "capture" and first.get("clock") == "perf_counter_ns"
                    and type(start) is int and type(end) is int and 0 <= start <= end):
                elapsed = (end - start) / 1e6
            self.totals["measured" if elapsed is not None else "unknown_origin"] += 1
            self._close("displayed", elapsed)

    def snapshot(self):
        values = sorted(t for _, t in self.samples if t is not None and isfinite(t))
        return dict(totals=self.totals.copy(), window=self.samples.maxlen, outcomes=len(self.samples),
                    start="first_capture_ns", endpoint="first_advice_widget_update_idle",
                    latency_ms=dict(n=len(values), median=median(values) if values else None,
                                    p95=values[ceil(.95*len(values))-1] if values else None,
                                    maximum=values[-1] if values else None))

    def summary(self):
        result = self.snapshot()
        c, metric = result["totals"], result["latency_ms"]
        lines = [f"建议窗口 {c['requested']} · 已更新显示 {c['displayed']} · 同文未刷新 {c['unchanged']} · "
                 f"无建议 {c['no_advice']} · 失效 {c['invalidated']} · 计算中 {c['pending']}",
                 f"首张图开始采集至建议控件首次更新 · 最近 {result['outcomes']} 个已结束窗口 · 可测 {metric['n']} 个"]
        if metric["n"]:
            lines.append(f"中位 {metric['median']:.1f} 毫秒 · P95 {metric['p95']:.1f} 毫秒 · "
                         f"最长 {metric['maximum']:.1f} 毫秒")
        if c["unknown_origin"]:
            lines.append(f"缺少真实采集起点的 {c['unknown_origin']} 次更新未计入时延。")
        return "\n".join(lines)


class RecordingHealth:
    def __init__(self):
        from .timing88 import CaptureTimings, WINDOW
        self.frames = CaptureTimings()
        self.advice = AdviceTimings(WINDOW)
        self.counts = None
        self.error = None
        self.saved = False

    def finish(self, monitor):
        self.advice.clear()
        self.counts = monitor.counts.copy() if monitor is not None else {}

    def summary(self, monitor=None):
        counts = self.counts if self.counts is not None else getattr(monitor, "counts", None)
        lines = ["本次性能汇总 · 计时截至面板控件更新，未测量屏幕物理刷新",
                 self.frames.summary(counts), self.advice.summary()]
        if self.error:
            lines.append("时延汇总未保存 · " + self.error)
        elif self.saved:
            lines.append("已保存至本次录像目录的 timing88.json")
        return "\n".join(lines)

    def save(self, directory):
        """Called by the archive worker only. Telemetry failure cannot abort sealing."""
        try:
            self.error = self.frames.save(directory, counts=self.counts, advice=self.advice.snapshot())
            self.saved = self.error is None
        except Exception as exc:
            self.error = f"写入异常 · {type(exc).__name__}"


def archive_session(session, recording, archive_db, history_db, health):
    audit = vars(recording).get("audit141") if recording is not None and hasattr(recording,"__dict__") else None
    if audit is not None:
        audit.finish()
    if recording is not None and health is not None:
        health.save(recording.video.parent)
    return session.run(recording, archive_db, history_db)

