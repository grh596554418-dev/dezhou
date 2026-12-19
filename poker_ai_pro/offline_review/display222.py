"""Turn-level Tk timing, independent of calculation keys and freshness gates."""
from pathlib import Path
from time import perf_counter_ns
from tkinter import TclError

from . import latency80


def visibility(widget):
    try:
        flags = widget.winfo_ismapped(), widget.winfo_viewable()
        if all(isinstance(flag, int) for flag in flags):
            return "mapped" if all(flags) else "hidden"
    except (TclError, AttributeError):
        pass
    return "unknown"


class Turn:
    def __init__(self, number, hand, street, frame, path, timing):
        self.hand, self.street, self.path = hand, street, path
        self.frame = frame
        self.open = True
        self.deadlines = {}
        self.row = dict(window=number, first_frame=frame, first_capture_ns=timing.get("capture_ns"),
                        source=timing.get("source"), clock="perf_counter_ns",
                        first_ready_ns=None, first_ready_ms=None, first_grade=None, first_kind=None)

    def deadline(self, key, limit):
        # The solver still verifies its evidence each frame. A fresh proof of
        # the same action does not restart this display budget.
        if isinstance(key, tuple) and key and key[-1][0]=="formal":
            enabled, choice = key[-1][1]
            if choice:
                choice = tuple(pair for pair in choice if pair[0]!="evidence")
                key = (*key[:-1], ("formal", (enabled, choice)))
        if key is None:
            return limit
        return self.deadlines.setdefault(key, limit)

    def record(self, view, event, reason, *, end=None, grade=None):
        visible = visibility(view.training_text)
        ready = bool(grade and grade["ready"])
        first = False
        if ready:
            if visible != "mapped":
                event = visible
            elif self.row["first_ready_ns"] is None:
                event, first = "ready", True
                self.row.update(first_ready_ns=end, first_grade=grade["grade"], first_kind=grade["kind"],
                                first_ready_ms=latency80.ms(self.row["first_capture_ns"], end))
            else:
                event = "retained"
        data = dict(self.row, frame=self.frame, event=event, reason=reason, visibility=visible,
                    status=(reason if grade else event), grade=grade and grade["grade"],
                    kind=grade and grade["kind"], widget_ns=end, at_ns=end or perf_counter_ns(),
                    first_ready=first, ready=ready and visible=="mapped")
        view.last_display222 = data
        if isinstance(self.path, Path) and self.path.name == "training_advice.jsonl":
            try:
                if getattr(view, "latency_stream", None) is None:
                    view.latency_stream = latency80.Stream()
                view.latency_stream.submit(self.path.with_name("training_display222.jsonl"), data)
            except Exception as exc:
                view.last_notice = f"显示计时日志写入失败 · {exc}"
        return data


def begin(view, frame, path, timing, hand=None, street=None):
    turn = getattr(view, "_turn222", None)
    if turn and ((turn.hand and hand and turn.hand != hand) or
                 (turn.street and street and turn.street != street) or turn.path != path):
        withdraw(view, "window_changed")
        turn = None
    if not turn:
        view._windows222 = getattr(view, "_windows222", 0)+1
        view._turn222 = Turn(view._windows222, hand, street, frame, path, timing or {})
    else:
        turn.hand, turn.street = hand or turn.hand, street or turn.street
        turn.frame, turn.open = frame, True


def raw_turn(view, observation, state, frame, path, timing):
    """Observe the first action controls even before a valid state is available."""
    signal = observation.fields.get("hero.to_act")
    if signal is None or signal.value is not True:
        return False
    current = state.evidence == observation.frame_id
    begin(view, frame, path, timing, state.hand_id if current else None, state.street if current else None)
    return True


def withdraw(view, reason):
    turn = getattr(view, "_turn222", None)
    if not turn:
        return
    if turn.open:
        turn.open = False
        event = {"expired":"expired", "not_ready":"waiting"}.get(reason, "withdrawn")
        turn.record(view, event, reason)
    if reason in ("turn_lost", "hand_changed", "room_changed", "window_changed", "shutdown"):
        view._turn222 = None
