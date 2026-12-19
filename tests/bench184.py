"""Offline replay of complete READY requests, omitting history and exact bundles.

Usage: python -B -X utf8 -m tests.bench184 <recording directory>
Time windows are upper bounds from recorded UI and capture timestamps. The
log cannot prove when a widget was physically displayed or invalidated.
"""
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
from sys import argv
from time import monotonic

from poker_ai_pro.offline_review.training_capture import TrainingAdvice


def elapsed(start, end):
    return round((end-start)/1e9, 4)


def run(folder):
    def read(filename):
        with (folder / filename).open(encoding="utf8") as f:
            for line in f:
                yield json.loads(line)
    inputs = {r["input_snapshot"]["replay"]["frame"]: r
              for r in read("p2g54_decisions.jsonl") if r["ledger_status"] == "READY"}
    signals = {}
    for x in read("latency80.jsonl"):
        data = x["latency80"]
        advice = x.get("advice") or {}
        signals[x["frame"]] = (data["capture_ns"], data["widgets_ns"],
                               advice.get("first_frame"), (advice.get("first") or {}).get("request_ns"),
                               advice.get("widget_ns"), x["status"])
    counts = Counter()
    for frame, row in inputs.items():
        capture, _, first, start, widget, status = signals[frame]
        if first != frame:
            continue
        last = frame
        while last+1 in inputs and signals[last+1][2] == first:
            last += 1
        end = signals[last+1][1] if last+1 in signals else None
        # Only advance to the next frame if processed before the old expiry.
        limit = capture + 2_000_000_000
        for i in range(first+1, last+1):
            if signals[i][4] is None or signals[i][4] >= limit:
                break
            limit = min(capture + 8_000_000_000, signals[i][0] + 2_000_000_000)
        if end is not None:
            limit = min(limit, end)
        with closing(TrainingAdvice()) as ui:
            t = monotonic()
            ui.update(row)
            feedback = monotonic() - t
            if ui.job:
                ui.job.result(timeout=90)
                ui.update(row)
            duration = monotonic()-t
            data = ui.rendered[0] if ui.rendered else {}
            verdict = ui.decision["status"]
            counts[verdict] += 1
            print(json.dumps(dict(frame=frame,through=last,old_status=status,
                old_pending_to_next_widgets_s=elapsed(widget,end) if end else None,
                old_usable_from_request_upper_s=elapsed(start,limit),
                offline_first_ms=round(feedback*1000,2),offline_s=round(duration,4),
                status=verdict,level=ui.decision.get("level"),reason=(data.get("baseline",{}).get("squid86") or {}).get("reason"),
                samples=data.get("samples"),verification=(ui.decision.get("verify81") or {}).get("status"))),flush=True)
    print(dict(READY_frames=len(inputs),offline_decisions=dict(counts)))


if __name__ == "__main__":
    run(Path(argv[1]))
