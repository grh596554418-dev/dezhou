"""Audit consecutive hero action windows from ordered, local JSONL records.

Each frame (including inactive frames) supplies source, frame, capture_ns and
hero_to_act. Optional fields are hand_id, street, status, kind, advice,
elapsed_ms and reason. Only explicit ready decisions with a known hand, street
and nonempty advice count. elapsed_ms is a measured per-frame wait, never a
claim about when an actual desktop rendered the result.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path


KINDS = ("formal", "robust", "simulation", "hint", "unknown")
READY = KINDS[:3]


def replay_records(raw, sealed, *, source):
    """Join trusted, decoded replay observations to the sealed evaluator output.

    The CLI never loads pickle. Keep observations lacking an evaluation so a
    missing result cannot disappear from the denominator.
    """
    results = {}
    for result in sealed[3]:
        frame = result[0]
        if type(frame) is not int or not 0 <= frame < len(raw) or frame in results:
            raise ValueError(f"Duplicate or invalid result frame {frame!r}")
        results[frame] = result
    for frame, (observation, state, *_) in enumerate(raw):
        turn = observation.fields.get("hero.to_act")
        row = dict(source=source, frame=frame, capture_ns=observation.capture_ns,
                   hero_to_act=turn.value if turn is not None else None,
                   hand_id=state.hand_id, street=state.street, reason=state.status)
        result = results.get(frame)
        if result is not None:
            if (result[1], result[2]) != (state.hand_id, state.street):
                raise ValueError(f"Replay identity mismatch at {source}/{frame}")
            kind = result[11] if len(result) > 11 else "simulation"
            reason = result[7] if result[6] == "missing_total" else result[5] or result[4]
            row.update(status=result[6], kind=kind, advice=result[7],
                       reason=reason or result[6],
                       elapsed_ms=None if result[10] is None else round(result[10]*1000, 3))
        yield row


def _kind(row):
    kind = row.get("kind")
    text = row.get("advice")
    if not isinstance(text, str) or not text.strip():
        return "unknown"
    if kind == "hint" and row.get("status") in ("hint", "ready"):
        return "hint"
    if (row.get("status") == "ready" and kind in READY and row.get("hand_id")
            and row.get("street") in ("preflop","flop","turn","river")):
        return kind
    return "unknown"


def _window(rows):
    first, last = rows[0], rows[-1]
    kinds = [_kind(r) for r in rows]
    best = next(k for k in KINDS if k in kinds)
    ready = [r for r,k in zip(rows,kinds) if k in READY]
    reasons = Counter(str(r.get("reason") or r.get("status") or "missing")
                      for r,k in zip(rows,kinds) if k not in READY)
    start = first["capture_ns"]
    def elapsed(r):
        return (r["capture_ns"] - start) / 1_000_000
    earliest = ready[0] if ready else None
    wait = earliest.get("elapsed_ms") if earliest else None
    return dict(source=first["source"], first_frame=first["frame"], last_frame=last["frame"],
                start_ns=start, end_ns=last["capture_ns"], frames=len(rows),
                hand_id=next((r["hand_id"] for r in rows if r.get("hand_id")), None),
                street=next((r["street"] for r in rows if r.get("street")), None),
                kind=best, ready=bool(ready), counts=dict(Counter(kinds)), reasons=dict(reasons),
                first_ready_frame=earliest["frame"] if earliest else None,
                first_kind=_kind(earliest) if earliest else None,
                first_ready_ms=round(elapsed(earliest),3) if earliest else None,
                first_advice_ms=round(elapsed(earliest)+wait,3) if wait is not None else None)


def report(records):
    """Split on explicit hand/street changes, gaps, source changes or loss of turn."""
    windows = []
    active = []
    history = {}
    hand = street = None
    frames = 0
    for r in records:
        frames += 1
        source, frame, stamp = r["source"], r["frame"], r["capture_ns"]
        if (not isinstance(source,str) or not source.strip() or type(frame) is not int
                or frame < 0 or type(stamp) is not int or stamp < 0):
            raise ValueError(f"Invalid source or frame at row {frames}")
        prior = history.get(source)
        if prior and (frame <= prior[0] or stamp < prior[1]):
            raise ValueError(f"Unordered or duplicate frame {source}/{frame}")
        history[source] = frame, stamp
        wait = r.get("elapsed_ms")
        if wait is not None and (type(wait) not in (int,float) or not math.isfinite(wait) or wait < 0):
            raise ValueError(f"Invalid elapsed_ms at {source}/{frame}")
        turn = r.get("hero_to_act") is True
        current_hand, current_street = r.get("hand_id"), r.get("street")
        if active and (not turn or source != active[-1]["source"] or frame != active[-1]["frame"]+1
                       or (hand and current_hand and hand != current_hand)
                       or (street and current_street and street != current_street)):
            windows.append(_window(active))
            active = []
            hand = street = None
        if turn:
            active.append(r)
            hand = current_hand or hand
            street = current_street or street
    if active:
        windows.append(_window(active))
    counts = Counter(w["kind"] for w in windows)
    def hands(ready_only):
        return len({(w["source"],w["hand_id"]) for w in windows
                    if w["hand_id"] and (not ready_only or w["ready"])})
    ready = sum(w["ready"] for w in windows)
    summary = dict(frames=frames, active_frames=sum(w["frames"] for w in windows),
                   windows=len(windows), ready=ready, hands=hands(False), ready_hands=hands(True),
                   coverage=ready/len(windows) if windows else None,
                   unknown_hand_windows=sum(not w["hand_id"] for w in windows),
                   **{k:counts[k] for k in KINDS})
    return {"summary":summary, "windows":windows}


def read_jsonl(path):
    with Path(path).open(encoding="utf-8-sig") as data:
        for line in data:
            if line.strip():
                yield json.loads(line)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl", nargs="+", type=Path)
    args = parser.parse_args(argv)
    result = report(r for path in args.jsonl for r in read_jsonl(path))
    print(json.dumps(result,ensure_ascii=False,allow_nan=False))


if __name__ == "__main__":
    main()
