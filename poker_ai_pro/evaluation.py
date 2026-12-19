"""Evaluate frozen manual labels against independent reads."""

from collections import Counter, defaultdict
import json
import re

import cv2
from PIL import Image

from . import __version__
from .audit import hash_file
from .vision import LegacyVision


def labels_for(case):
    for field, key in (("table_id", "table"), ("dealer", "dealer"),
                       ("pot.total", "pot"), ("squid.remaining", "squid"), ("hero.to_act", "hero_to_act")):
        if key in case:
            yield field, field, case[key]
    for key, count in (("board", 5), ("hero", 2), ("hero_dim", 2)):
        if key in case:
            for index in range(count):
                card = case[key][index] if index < len(case[key]) else False
                slot = "hero" if key == "hero_dim" else key
                yield f"{slot}.{index+1}", f"{key}.card" if card else f"{key}.empty", card
    for seat in range(1, 10):
        number = str(seat)
        if number in case.get("names", {}):
            yield f"seat.{seat}.name", "name.visible", case["names"][number]
        if number in case.get("stacks", {}):
            yield f"seat.{seat}.stack", "stack.visible", case["stacks"][number]
        if "bets" in case and seat not in case.get("bet_unknown", ()):
            bet = case["bets"].get(number, 0)
            yield f"seat.{seat}.bet", "bet.positive" if bet else "bet.zero", bet
        if case.get("occupied_all") or number in case.get("occupied", {}):
            expected = case.get("occupied", {}).get(number, True)
            yield f"seat.{seat}.occupied", "seat.occupied" if expected else "seat.empty", expected
        if "owners" in case or number in case.get("squid_seats", {}):
            expected = case.get("squid_seats", {}).get(number)
            if expected is None:
                expected = "present" if seat in case["owners"] else "absent"
            yield f"squid.seat.{seat}", "squid.holder", expected
    for field in case.get("unknown", ()):
        yield field, "known_occlusion", None


def load_case(case, recordings, screenshots):
    if "png" in case:
        prefix = case["png"]
        if not isinstance(prefix, str) or re.fullmatch(r"[0-9a-fA-F-]{1,36}", prefix) is None:
            raise ValueError("Expected a clipboard screenshot ID or prefix.")
        matches = sorted(screenshots.glob(f"codex-clipboard-{prefix}*.png"))
        if len(matches) != 1:
            raise FileNotFoundError(f"Expected one screenshot for {prefix}, found {len(matches)}.")
        path = matches[0]
        with Image.open(path, formats=("PNG",)) as image:
            return image.copy(), path, 0, "legacy-h5-compact"
    session = case.get("session", "20261201_"+case["batch"])
    if not isinstance(session, str) or re.fullmatch(r"\d{8}_\d{6}", session) is None:
        raise ValueError("Expected session in YYYYMMDD_HHMMSS format.")
    if "event_png" in case:
        index = case["event_png"]
        if type(index) is not int or index < 1:
            raise ValueError("Expected a positive event screenshot index.")
        path = recordings / session / "event_frames" / f"event_{index:05}.png"
        with Image.open(path, formats=("PNG",)) as image:
            return image.copy(), path, index, "legacy-h5-full"
    path = recordings / session / "video.mp4"
    if not path.is_file():
        raise FileNotFoundError(str(path))
    video = cv2.VideoCapture(str(path))
    try:
        fps = video.get(cv2.CAP_PROP_FPS)
        if not fps > 0:
            raise ValueError(f"Invalid video frame rate for {path}.")
        frame_index = round(case["second"]*fps)
        if not video.set(cv2.CAP_PROP_POS_FRAMES, frame_index):
            raise ValueError(f"Seek failed for {path} at {case['second']} seconds.")
        ok, frame = video.read()
        if not ok:
            raise ValueError(f"Decode failed for {path} at {case['second']} seconds.")
        return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), path, frame_index, "legacy-h5-full"
    finally:
        video.release()


def ratios(counter):
    count = sum(counter.values())
    issued = counter["correct"]+counter["wrong"]
    return {"labeled": count, "correct": counter["correct"], "wrong": counter["wrong"],
            "unknown": counter["unknown"], "coverage": issued/count if count else None,
            "accuracy_when_issued": counter["correct"]/issued if issued else None,
            "accuracy_all": counter["correct"]/count if count else None}


def evaluate(labels, recordings, screenshots, templates=None, tesseract=None, *, layout_override=None):
    manifest = json.loads(labels.read_text(encoding="utf-8-sig"))
    stats = defaultdict(Counter)
    per_batch = defaultdict(lambda: defaultdict(Counter))
    holders = Counter()
    cases, failures, unavailable = [], [], []
    sources, readers = {}, {}
    occluded = Counter()
    for case in manifest["cases"]:
        try:
            image, path, index, layout = load_case(case, recordings, screenshots)
        except (OSError, ValueError) as exc:
            unavailable.append({"case": case, "reason": str(exc)})
            continue
        layout = layout_override or layout
        key = str(path.resolve())
        with image:
            if layout not in readers:
                readers[layout] = LegacyVision(layout, templates, tesseract)
            observation = readers[layout].read(image, f"{key}:{index}", key, 0)
            if key not in sources:
                sources[key] = {"sha256": hash_file(path), "size": image.size, "layout": layout}
        cases.append({"batch": case["batch"], "source": key, "frame": index, "status": observation.status})
        for field, category, expected in labels_for(case):
            result = observation.fields.get(field)
            actual = result.value if result is not None else None
            reason = result.reason if result is not None else observation.status
            if category == "known_occlusion":
                result_kind = "withheld" if actual is None else "unsafe_output"
                occluded[result_kind] += 1
                if actual is None:
                    continue
            else:
                result_kind = "unknown" if actual is None else "correct" if (
                    type(actual) is type(expected) and actual == expected) else "wrong"
                stats[category][result_kind] += 1
                per_batch[case["batch"]][category][result_kind] += 1
                if category == "squid.holder" and expected == "present":
                    holders["positive_labels"] += 1
                if category == "squid.holder" and actual == "present":
                    holders["positive_outputs"] += 1
                    holders["true_positives"] += expected == "present"
                if result_kind == "correct":
                    continue
            failures.append({"batch": case["batch"], "source": key, "frame": index,
                             "field": field, "expected": expected, "actual": actual,
                             "reason": reason, "outcome": result_kind})
    true_positives = holders["true_positives"]
    return {
        "version": __version__, "label_sha256": hash_file(labels), "protocol": manifest["protocol"],
        "cases": cases, "sources": sources, "unavailable": unavailable,
        "overall": {key: ratios(count) for key, count in sorted(stats.items())},
        "by_batch": {batch: {key: ratios(count) for key, count in sorted(values.items())}
                     for batch, values in sorted(per_batch.items())},
        "squid_positive": dict(holders, precision=true_positives/holders["positive_outputs"]
                               if holders["positive_outputs"] else None,
                               recall=true_positives/holders["positive_labels"]
                               if holders["positive_labels"] else None),
        "occlusion": {key: occluded[key] for key in ("withheld", "unsafe_output")},
        "failures": failures,
        "native_ldplayer_validation": "not_verified", "real_adb": "not_verified",
        "original_zip": "not_verified", "hand_rule_verification": "incomplete",
    }
