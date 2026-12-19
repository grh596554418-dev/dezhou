"""Bounded timing and monetary evidence for one continuous desktop recording."""


def _amount(v):
    return type(v) is int and v >= 0


def conservation(observation, state):
    """Compare same-frame readings. Never assume that a hidden chip stack is zero."""
    def read(key):
        f = observation.fields.get(key)
        return f.value if f is not None and .78 <= f.confidence <= 1 else None

    total, collected = read("pot.total"), read("pot.collected")
    visible = tuple(read(f"seat.{seat}.bet") for seat in range(1, 10))
    current = state.evidence == observation.frame_id and observation.status == "ok"
    wagers = visible
    basis = "display"
    conflict = current and bool(getattr(state, "money_conflict", None))
    if current and state.status == "ok":
        proof = getattr(state,"collected237",())
        if proof and proof[2] == collected:
            collected, basis = proof[1], "collected237"
        accepted = getattr(state, "contributions", None)
        if accepted is not None:
            folded = getattr(state, "folded217", ())
            if (len(accepted) != 9 or not all(map(_amount, accepted))
                    or any(v is not None and v != a and i not in folded
                           for i,(v,a) in enumerate(zip(visible,accepted),1))):
                conflict = True
            elif None in visible or folded and visible != tuple(accepted):
                wagers, basis = tuple(accepted), "reconciled_state"
        if total is not None and getattr(state, "pot", total) != total:
            conflict = True
    numbers = (total, collected, *wagers)
    invalid = any(v is not None and not _amount(v) for v in numbers)
    complete = None not in numbers and not invalid
    difference = total - collected - sum(wagers) if complete else None
    if invalid or conflict or (difference is not None and difference != 0):
        status = "conflict"
    elif complete and observation.status == "ok":
        status = "balanced"
    else:
        status = "unknown"
    return dict(status=status, basis=basis, total=total, collected=collected, wagers=wagers,
                visible_wagers=visible, difference=difference,
                missing=[key for key, amount in zip(("pot.total", "pot.collected",
                         *(f"seat.{s}.bet" for s in range(1, 10))), numbers) if amount is None])


class Monitor:
    """Measure start-to-start intervals only. Worker queue drops do not imply missing actions."""

    def __init__(self, ttl_ns=2_000_000_000):
        self.ttl_ns = ttl_ns
        self.previous = None
        self.last = None
        self.counts = dict(frames=0, queue_skipped=0, stale=0, clock_errors=0, gaps=0,
                           worker_gaps=0, balanced=0, unknown=0, conflict=0)
        self._reset_pending()

    def _reset_pending(self):
        self.skipped = self.stale = 0
        self.max_interval = self.clock_error = None

    def _include(self, timing):
        skipped = timing.get("queue_skipped", 0)
        self.skipped += skipped
        self.counts["queue_skipped"] += skipped
        interval = timing.get("worker_max_interval_ns")
        if interval is not None:
            self.max_interval = max(self.max_interval or 0, interval)

    def reject(self, timing, *, clock_error=None):
        self._include(timing)
        if clock_error:
            self.clock_error = clock_error
            self.counts["clock_errors"] += 1
        else:
            self.stale += 1
            self.counts["stale"] += 1

    def accept(self, timing, observation, state):
        self._include(timing)
        stamp = timing["capture_ns"]
        delta = None if self.previous is None else stamp - self.previous
        if stamp != observation.capture_ns or delta is not None and delta <= 0:
            self.clock_error = "采集时间倒序或时基不一致"
            self.counts["clock_errors"] += 1
        worker_gap = self.max_interval is not None and self.max_interval >= self.ttl_ns
        gap = delta is not None and delta >= self.ttl_ns
        reason = self.clock_error
        if gap and reason is None:
            reason = f"相邻读图的采集间隔 {delta/1e6:.0f} 毫秒，无法确认间隔内的行动"
        money = conservation(observation, state)
        self.counts["frames"] += 1
        self.counts["gaps"] += int(gap)
        self.counts["worker_gaps"] += int(worker_gap)
        self.counts[money["status"]] += 1
        self.last = dict(frame=observation.frame_id, seq=timing.get("seq"), previous_capture_ns=self.previous,
                         capture_ns=stamp, interval_ns=delta, ttl_ns=self.ttl_ns,
                         worker_max_interval_ns=self.max_interval, worker_gap=worker_gap,
                         queue_skipped=self.skipped, stale_skipped=self.stale,
                         gap=gap, clock_error=self.clock_error, gap_reason=reason,
                         pot=money, counts=self.counts.copy())
        self.previous = stamp
        self._reset_pending()
        return self.last

    def summary(self):
        c = self.counts
        return (f"本次读图 {c['frames']} 帧 · 队列跳过 {c['queue_skipped']} · 过期 {c['stale']} · "
                f"读图间隔超限 {c['gaps']} · 后台采集间隔超限 {c['worker_gaps']} · 时间异常 {c['clock_errors']}\n"
                f"底池核对 · 一致 {c['balanced']} · 缺项 {c['unknown']} · 冲突 {c['conflict']}")


def describe(row):
    def duration(n):
        return "无上帧" if n is None else f"{n / 1e6:.1f} 毫秒"

    money = row["pot"]
    lines = [f"当前帧 {row['frame']} · 后台序号 {row['seq']} · 队列跳过 {row['queue_skipped']} · 过期 {row['stale_skipped']}",
             f"相邻读图的采集间隔 {duration(row['interval_ns'])} · 后台最长采集间隔 {duration(row['worker_max_interval_ns'])}",
             f"断档阈值 {duration(row['ttl_ns'])} · 队列跳过不代表已漏记行动"]
    if row.get("gap_reason"):
        lines.append(row["gap_reason"])
    if row.get("blocked_reason"):
        lines.append("本手暂停补录 · " + row["blocked_reason"])
    if money["status"] == "unknown":
        lines.append("底池待核 · 已归池额、总池或九席下注尚未核齐")
    elif money["difference"] is None:
        lines.append("底池冲突 · 原始金额与已确认账本不符或金额无效")
    else:
        status = "一致" if money["status"] == "balanced" else "冲突"
        basis = "含账本已核金额" if money["basis"] == "reconciled_state" else "当前画面"
        lines.append(f"底池{status}（{basis}） · 总池 {money['total']} − 已归池 {money['collected']} "
                     f"− 九席下注 {sum(money['wagers'])} = {money['difference']}")
    return "\n".join(lines)

