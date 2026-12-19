"""Monotonic offline replay telemetry. A terminal row is written once per attempt."""
from ctypes import POINTER, Structure, byref, c_size_t, sizeof
import ctypes
from ctypes.wintypes import DWORD, BOOL, HANDLE
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
from threading import Lock, get_ident
from time import monotonic_ns, perf_counter_ns, process_time_ns, thread_time_ns
from uuid import uuid4

BUDGET_NS = 5_000_000_000
STAGES = tuple(f"T{i}" for i in range(13))


class _Memory(Structure):
    _fields_ = [("cb", DWORD), ("faults", DWORD)] + [(name, c_size_t) for name in (
        "peak_working_set", "working_set", "quota_peak_paged", "quota_paged",
        "quota_peak_nonpaged", "quota_nonpaged", "pagefile", "peak_pagefile")]


def _memory_counters():
    if not hasattr(ctypes, "windll"):
        return None
    record = _Memory()
    record.cb = sizeof(record)
    get_process = ctypes.windll.kernel32.GetCurrentProcess
    get_process.restype = HANDLE
    fetch = ctypes.windll.psapi.GetProcessMemoryInfo
    fetch.argtypes = (HANDLE, POINTER(_Memory), DWORD)
    fetch.restype = BOOL
    return record if fetch(get_process(), byref(record), record.cb) else None


def peak_working_set():
    record = _memory_counters()
    return record.peak_working_set if record else None


def current_working_set():
    record = _memory_counters()
    return record.working_set if record else None


def display_barrier(widget):
    """Windows compositor completion boundary for a viewable status widget."""
    if not widget.winfo_viewable():
        return False
    try:
        return ctypes.windll.dwmapi.DwmFlush() == 0 and bool(widget.winfo_viewable())
    except (OSError, AttributeError):
        return False


class TimingAttempt:
    def __init__(self, path, start, index=None, *, data_class="UNKNOWN"):
        self.path = Path(path)
        self.attempt_id = uuid4().hex
        self.dispatch_ns = start
        self.index = index
        self.data_class = data_class
        self.cpu_start = process_time_ns()
        self._marks = {}
        self._resources = {}
        self._lock = Lock()
        self._finished = False
        self.task_id = None
        self._decision = {}

    def mark(self, stage, at=None):
        with self._lock:
            if self._finished or stage in self._marks:
                return
            self._marks[stage] = monotonic_ns() if at is None else at
            if at is None:
                self._resources[stage] = dict(thread_id=get_ident(), thread_cpu_ns=thread_time_ns(),
                                              wall_ns=perf_counter_ns(), working_set_bytes=current_working_set())

    def bind_attempt(self, decision):
        with self._lock:
            if not self._finished:
                self._decision = {key: decision.get(key) for key in (
                    "decision_id", "task_id", "hand_id", "state_version", "ledger_status",
                    "data_class", "input_snapshot")}

    @property
    def has_signal(self):
        return "T0" in self._marks

    @property
    def deadline_ns(self):
        return self._marks.get("T0", self.dispatch_ns) + BUDGET_NS

    def _measure(self, first, second):
        a, b = self._resources.get(first), self._resources.get(second)
        if a is None or b is None:
            return dict(wall_ms=None,thread_cpu_ms=None,thread_id=None,rss_delta_bytes=None)
        same_thread = a["thread_id"] == b["thread_id"]
        start, end = a["working_set_bytes"], b["working_set_bytes"]
        return dict(wall_ms=(b["wall_ns"]-a["wall_ns"])/1e6,
                    thread_cpu_ms=(b["thread_cpu_ns"]-a["thread_cpu_ns"])/1e6 if same_thread else None,
                    thread_id=a["thread_id"] if same_thread else None,
                    rss_delta_bytes=end-start if start is not None and end is not None else None)

    def finish(self, status, decision=None, *, detail=None, metrics=None):
        with self._lock:
            if self._finished:
                return
            decision = decision or self._decision
            marks = {name: self._marks.get(name) for name in STAGES}
            start, end = marks["T0"], marks["T12"]
            phase_pairs = {
                "vision": ("vision_started", "T1"), "state": ("T1", "T2"),
                "ledger": ("ledger_started", "T3"), "legal": ("legal_started", "T4"),
                "strategy": ("strategy_started", "T5"), "range": ("range_started", "T6"),
                "equity": ("equity_started", "T7"), "ev": ("ev_started", "T8"),
                "fusion": ("fusion_started", "T9"), "finalize": ("finalize_started", "T10"),
                "jsonl": ("jsonl_started", "jsonl_done"), "tk_write": ("T11", "tk_write_done"),
                "tk_redraw": ("tk_write_done", "T12"), "queue": ("submitted", "worker_started"),
                "result_dispatch": ("worker_done", "T11"),
                "journal_lock_wait": ("journal_lock_requested", "journal_lock_acquired"),
            }
            phases = {name: self._measure(first, second) for name,(first,second) in phase_pairs.items()}
            cpu_segments = {f"{a}_to_{b}": self._measure(a,b)["thread_cpu_ms"]
                            for a,b in zip(STAGES, STAGES[1:])}
            snap = decision.get("input_snapshot") or {}
            replay = snap.get("replay") or {}
            state = snap.get("state") or {}
            ids = replay.get("event_ids")
            identity = [state.get("table_id"), state.get("hand_id"), state.get("street"), ids]
            namespace = decision.get("data_class")
            if namespace in (None, "UNKNOWN"):
                namespace = self.data_class
            audited = (start is not None and decision.get("ledger_status") == "READY"
                       and namespace == "VERIFIED" and isinstance(ids, list) and all(identity[:3]))
            opportunity_id = sha256(json.dumps(identity, separators=(",", ":")).encode()).hexdigest() if audited else None
            stages = decision.get("stages") or metrics or {}
            result = dict(attempt_id=self.attempt_id, decision_id=decision.get("decision_id"),
                          task_id=decision.get("task_id") or self.task_id, frame=self.index,
                          hand_id=decision.get("hand_id"), state_version=decision.get("state_version"),
                          opportunity_id=opportunity_id, source_sha256=replay.get("source_sha256"),
                          data_class=namespace, status=status, detail=detail,
                          marks_ns=marks, auxiliary_marks_ns={k:v for k,v in self._marks.items() if k not in STAGES},
                          dispatch_ns=self.dispatch_ns, deadline_ns=self.deadline_ns,
                          elapsed_ms=(end-start)/1e6 if status=="DELIVERED" and start is not None and end is not None else None,
                          completion_reason=None if status=="DELIVERED" else status,
                          diagnostic_to_display_ms=(end-self.dispatch_ns)/1e6 if end is not None else None,
                          process_cpu_ms=(process_time_ns()-self.cpu_start)/1e6,
                          process_lifetime_peak_working_set_bytes=peak_working_set(),
                          stages=stages, thread_cpu_segments_ms=cpu_segments,
                          phase_profile=phases, resource_marks=self._resources,
                          player_count=len(replay["stacks"]) if isinstance(replay.get("stacks"),dict) else None,
                          pot=state.get("pot"),
                          action=(decision.get("final_decision") or {}).get("recommended_action"),
                          range_audit=decision.get("opponent_ranges"), ev_branch_count=stages.get("ev_terminal_branches"),
                          final_status=(decision.get("final_decision") or {}).get("decision_status"))
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(result, ensure_ascii=True, allow_nan=False)+"\n")
            self._finished = True


def distribution(rows, *, required_completions=100):
    """Use first attempt per independently identified opportunity for acceptance."""
    independent = {}
    for row in rows:
        if row["data_class"] == "VERIFIED" and row.get("opportunity_id"):
            independent.setdefault(row["opportunity_id"], row)
    eligible = list(independent.values())
    values = sorted(row["elapsed_ms"] for row in eligible if row["status"]=="DELIVERED" and row["elapsed_ms"] is not None)
    counts = {}
    for row in eligible:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    def percentile(p):
        return values[ceil(p*len(values))-1] if values else None
    total = len(eligible)
    return dict(attempts=len(rows), independent=total, delivered=len(values), status_counts=counts,
                success_rate=len(values)/total if total else None,
                timeout_rate=counts.get("CALCULATION_TIMEOUT",0)/total if total else None,
                undelivered_rate=(total-len(values))/total if total else None,
                failure_shares={k:v/total for k,v in counts.items() if k!="DELIVERED"},
                attempt_status_counts={status:sum(r["status"]==status for r in rows) for status in {r["status"] for r in rows}},
                p50_ms=percentile(.5), p90_ms=percentile(.9),
                p95_ms=percentile(.95) if len(values)>=required_completions else "NOT_MEASURED",
                p99_ms=percentile(.99), slowest_ms=max(values,default=None))


