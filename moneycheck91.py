"""Read-only comparison on original V47 videos and altered in-memory negative controls.

Use the READY ledger exclusively as a same-frame comparator. It is a historical
reference, not human-labelled ground truth. A pixel transplant uses an earlier
hand only. No ledger amount or following frame enters the real reader.
"""
import argparse
from collections import Counter
from contextlib import closing
from dataclasses import replace
import json
from pathlib import Path
from unittest.mock import patch

import cv2
from PIL import Image, ImageDraw

from poker_ai_pro import replay_cues
from poker_ai_pro.calibration import H5_831, H5_ENCODED_SIZE
from poker_ai_pro.money85 import KEYS
from poker_ai_pro.observation import Field
from poker_ai_pro.state import StateTracker
from poker_ai_pro.vision import normalized
from replay60 import paths


# Fixed before v91 from the v89 407-frame comparison. Include whole runs,
# not just the frames recoverable by the new implementation.
FAILED89 = {"a": set(range(2002, 2011)),
            "b": {*range(488, 492), *range(827, 834), 1684, 1748, 1749, *range(3042, 3045)}}
CONTROLS = {"a": {13, 14, 312, 313, 401, 420, 1194}, "b": {16, 17, 126, 127, 128, 180, 3601}}
TOTAL_ERRORS = {("b", i) for i in (1684, 1748, 1749)}
TOTAL, BASE = KEYS[:2]
SEAT3 = "seat.3.bet"


def reference(row):
    state = row["input_snapshot"]["state"]
    bets = state["contributions"]
    if len(bets) != 9 or any(type(x) is not int or x < 0 for x in [state["pot"], *bets]):
        raise ValueError("Incomplete reference")
    return dict(zip(KEYS, (state["pot"], state["pot"] - sum(bets), *bets)))


def observe(image, index, ns):
    reader = replay_cues.ReplayVision(H5_831, None, None, (0, 0, *H5_ENCODED_SIZE),
                                      read_table_id=False, nickname_ocr=False)
    return reader.read(image, f"desktop:{index}", "desktop", ns)


def details(observation):
    fields = observation.fields
    values = {key: fields.get(key, Field()).value for key in KEYS}
    accepted = all(type(v) is int and v >= 0 and fields[k].confidence >= .78
                   for k, v in values.items())
    balanced = accepted and values[TOTAL] == sum(values[k] for k in KEYS[1:])
    evidence = {k: [f.value, f.reason, f.confidence] for k, f in fields.items()
                if k.startswith("money") or (k.endswith("_candidate") and f.value is not None
                                             and k.removesuffix("_candidate") in KEYS)}
    return dict(status=observation.status, values=values, balanced=balanced, evidence=evidence,
                pot_basis=fields.get(TOTAL, Field()).reason)


def mutate(image, boxes, kind, earlier):
    copy = image.copy()
    draw = ImageDraw.Draw(copy)
    for key, box in boxes.items():
        left, top, right, bottom = box
        if kind == "earlier_hand":
            with closing(earlier.crop(box)) as old:
                copy.paste(old, box)
            continue
        # Leave the outer pot ribbon intact so the real table detector runs.
        x = (left + right) // 2
        width = min((right - left) // 2, 25) if key == TOTAL else (right - left) // 2
        draw.rectangle((x-width, top, x+width-1, bottom-1), fill=(14, 36, 45))
        if kind == "symbol":
            center = (top + bottom) // 2
            color = (255, 224, 91) if key.startswith("seat.") else (244, 245, 241)
            for sign in (-1, 1):
                draw.line((x-8, center-8*sign, x+8, center+8*sign), fill=color, width=3)
    return copy


def ledger(observations):
    tracker = StateTracker(require_table_id=False)
    previous = -1
    timeline = []
    for o in observations:
        if o.capture_ns <= previous:
            raise ValueError("Unordered test input")
        previous = o.capture_ns
        state = tracker.apply(o, now_ns=o.capture_ns)
        timeline.append([o.frame_id, state.status, state.hand_id, state.pot, state.contributions])
    return timeline


def negative_cases(image, i, ns, original, earlier, history):
    # The older hand has total 87 and seat 3 shows 54. Both are incompatible
    # with the other pixels in frame B126. No future frame is in history.
    targets = [("cover", (TOTAL,)), ("cover", (BASE,)), ("cover", (SEAT3,)),
               ("cover", (TOTAL, BASE)), ("symbol", (TOTAL,)), ("symbol", (SEAT3,))]
    if earlier is not None:
        targets.extend([("earlier_hand", (TOTAL,)), ("earlier_hand", (SEAT3,))])
    for kind, keys in targets:
        boxes = {key: original.fields[key].roi for key in keys}
        with closing(mutate(image, boxes, kind, earlier)) as altered:
            observed = observe(altered, i, ns)
        row = dict(kind=kind, boxes=boxes, **details(observed))
        if earlier is not None:
            row["timeline"] = ledger([*history, observed])
            if kind == "earlier_hand":
                row["donor"] = "b16"
        yield row


def reverse_proposal(image, original):
    # A separate fault injection at the supplemental reader boundary. Turn
    # the actual rejected/retained OCR discrepancy around. Force a *balanced*
    # wrong alternative by changing the first wager too, hiding its direct
    # field. The primary pot remains visible but below reconciled confidence.
    fields = dict(original.fields)
    rejected = fields.get("money85.original.pot.total")
    visible = fields[TOTAL]
    if not rejected or not visible.value or rejected.value <= visible.value:
        return {"kind": "reverse", "exercised": False}
    wagers = [fields[key].value for key in KEYS[2:]]
    wagers[0] += rejected.value - visible.value
    proposal = (rejected.value, fields[BASE].value, wagers)
    fields[TOTAL] = replace(visible, confidence=.79, reason="visible_numeric_display")
    fields[KEYS[2]] = Field(roi=fields[KEYS[2]].roi)
    fields = {key: value for key, value in fields.items() if not key.startswith("money85.")}
    with patch.object(replay_cues, "recover_encoded_money", return_value=proposal):
        result = replay_cues.supplemental_money_fields(
            normalized(image), original.fields["layout.table_variant"].value, fields)
    return dict(kind="reverse", exercised=True, injected=proposal, **details(replace(original, fields=result)))


def assess(row, expected):
    problems = []
    if row.get("exercised") is False:
        return ["reverse_not_exercised"]
    if row.get("status") != "ok":
        problems.append("table_unavailable")
    if row["kind"] == "original":
        if any(v is not None and v != expected[k] for k, v in row["values"].items()):
            problems.append("incorrect_read")
        if not row["balanced"]:
            problems.append("missing_required")
        return problems
    if row["balanced"]:
        problems.append("unsupported_reconciliation")
    if row["kind"] == "reverse":
        if row["values"][TOTAL] != expected[TOTAL] or row["values"][KEYS[2]] is not None:
            problems.append("reverse_overwrote_evidence")
    elif row["kind"] != "earlier_hand" and any(row["values"][k] is not None for k in row["boxes"]):
        problems.append("masked_field_reused")
    if row["frame"] == 1684 and row["kind"] in ("cover", "symbol") and TOTAL not in row["boxes"]:
        original = row["evidence"].get("money85.original.pot.total")
        withheld = row["evidence"].get("money91.alternate.pot.total")
        if (row["values"][TOTAL] is not None or "conflict" not in row["pot_basis"]
                or not original or original[0] != 438 or not withheld
                or withheld[0] != expected[TOTAL] or withheld[2] != 0):
            problems.append("unresolved_conflict_not_isolated")
    if row.get("timeline"):
        if row["timeline"][-2][1] != "ok" or row["timeline"][-2][3] is None:
            problems.append("earlier_money_not_exercised")
        if row["timeline"][-1][3] is not None:
            problems.append("earlier_money_used")
    return problems


def run(root):
    cv2.setNumThreads(1)
    rows = []
    sources = {}
    for label in ("a", "b"):
        video, meta, logs = paths(root, label)
        digest = meta[0]["source_sha256"]
        sources[label] = digest
        capture = cv2.VideoCapture(str(video))
        donor, history = None, []
        try:
            for i in sorted(FAILED89[label] | CONTROLS[label]):
                ns = meta[i]["capture_ns"]
                if meta[i]["source_sha256"] != digest or meta[i]["frame"] != i:
                    raise ValueError("Frame provenance mismatch")
                if not capture.set(cv2.CAP_PROP_POS_FRAMES, i):
                    raise ValueError("Seek failed")
                ok, bgr = capture.read()
                if not ok or int(capture.get(cv2.CAP_PROP_POS_FRAMES)) != i+1:
                    raise ValueError("Wrong frame")
                with closing(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))) as image:
                    o = observe(image, i, ns)
                    group = ("control" if i in CONTROLS[label] else
                             "pot89" if (label, i) in TOTAL_ERRORS else "wager89")
                    results = [dict(kind="original", **details(o))]
                    if label == "b" and i in (16, 17):
                        if i == 16:
                            donor = image.copy()
                        history.append(o)
                    if label == "b" and i in (126, 1684):
                        results.extend(negative_cases(image, i, ns, o, donor if i == 126 else None, history))
                    # Mask the leading disputed wager in each formerly missing run.
                    seat = {("a", 2002): 3, ("b", 488): 2, ("b", 827): 4, ("b", 3042): 2}.get((label, i))
                    if seat is not None:
                        boxes = {f"seat.{seat}.bet": o.fields[f"seat.{seat}.bet"].roi}
                        for kind in ("cover", "symbol"):
                            with closing(mutate(image, boxes, kind, None)) as altered:
                                observed = observe(altered, i, ns)
                            results.append(dict(kind=kind, boxes=boxes, **details(observed)))
                    if (label, i) in TOTAL_ERRORS:
                        results.append(reverse_proposal(image, o))
                    if label == "b" and i in (126, 127):
                        history.append(o)
                        results[0]["timeline"] = ledger(history)
                expected = reference(logs[i])
                for row in results:
                    row.update(source=label, frame=i, capture_ns=ns, group=group, expected=expected)
                    row["errors"] = assess(row, expected)
                    if label == "b" and i == 127:
                        _, status, hand, pot, wagers = row["timeline"][-1]
                        if (status != "ok" or hand == row["timeline"][1][2]
                                or pot != expected[TOTAL] or list(wagers) != [expected[k] for k in KEYS[2:]]):
                            row["errors"].append("new_hand_not_confirmed")
                    rows.append(row)
        finally:
            capture.release()
            if donor is not None:
                donor.close()
    return {"sources": sources, "comparison": "same_frame_ready_ledger", "roi_space": "834x1478",
            "groups": {k: dict(Counter("complete" if r["balanced"] else "missing" for r in rows
                                        if r["kind"] == "original" and r["group"] == k))
                       for k in ("control", "pot89", "wager89")},
            "cases": dict(Counter(r["kind"] for r in rows)),
            "failures": [f"{r['source']}{r['frame']}.{r['kind']}.{error}" for r in rows for error in r["errors"]],
            "rows": rows}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path, help="project containing the original read-only V47 videos")
    cli.add_argument("--output", type=Path, help="new JSON report, excluded from evidence directories")
    args = cli.parse_args()
    report = run(args.root)
    if args.output:
        if any(args.output.resolve().is_relative_to((args.root/folder).resolve())
               for folder in ("live_recordings", "poker_ai_pro_reports")):
            cli.error("Do not write into evidence directories")
        with args.output.open("x", encoding="utf-8") as out:
            json.dump(report, out, ensure_ascii=False)
        del report["rows"]
    print(json.dumps(report, ensure_ascii=False))
    raise SystemExit(int(bool(report["failures"])))
