"""Validate frozen action evidence against manually annotated continuous clips."""

import argparse
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from poker_ai_pro.audit import hash_file
from poker_ai_pro.video_geometry import match_geometry
from stage1_action_000443 import observations


def evaluate(root, labels):
    result = {}
    for session, spec in json.loads(labels.read_text(encoding="ascii")).items():
        folder = root / spec.get("session_dir", f"20261202_{session}")
        if "event_labels" in spec:
            expected = set(spec["event_labels"])
            images = folder / "event_frames"
            count = len(tuple(images.glob("*.png")))
            if count != spec["event_count"]:
                raise ValueError(f"Unexpected number of screenshots in {images}.")
            rows = list(observations(images, 0, count-1, None))
            if len(rows) != count:
                raise ValueError(f"Incomplete screenshot read in {images}.")
            positive = {index+1 for index, value, _ in rows if value is True}
            result[session] = {"source": str(images), "total": count, "labeled_positive": sorted(expected),
                              "observed_positive": sorted(positive), "missed": sorted(expected-positive),
                              "additional_positive": sorted(positive-expected)}
            continue
        source = folder / "video.mp4"
        png_number, frame_number = spec["anchor"]
        png = folder / "event_frames" / f"event_{png_number:05d}.png"
        capture = cv2.VideoCapture(str(source))
        try:
            if not capture.isOpened() or not capture.set(cv2.CAP_PROP_POS_FRAMES, frame_number):
                raise ValueError(f"Cannot seek {source}.")
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"Cannot decode {source}.")
            fps = capture.get(cv2.CAP_PROP_FPS)
            frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        finally:
            capture.release()
        with Image.open(png) as image:
            geometry = match_geometry(np.asarray(image.convert("L")), frame)
        entry = {"source": str(source), "sha256": hash_file(source), "anchor_png": str(png),
                 "anchor_frame": frame_number, "geometry": geometry, "fps": fps,
                 "video_frames": frame_count, "clips": []}
        result[session] = entry
        if geometry["content_rect"] is None:
            continue
        rect = tuple(geometry["content_rect"])
        for case in spec["clips"]:
            first, last = case["span"]
            on, off = case.get("active", (None, None))
            modal = case.get("modal", ())
            include_state = spec.get("include_state", False)
            observed = list(observations(source, first, last, rect, include_state=include_state))
            rows = [row[:3] for row in observed]
            if len(rows) != last-first+1:
                raise ValueError(f"Incomplete clip {case['name']}.")
            counts = Counter()
            missed, false_positive, modal_positive = [], [], []
            positives = []
            for index, value, _ in rows:
                if index in case.get("transition_unknown", ()):
                    counts["animation_excluded"] += 1
                    continue
                expected = on is not None and on <= index <= off
                if expected:
                    counts["positive"] += 1
                    if value is True:
                        positives.append(index)
                    else:
                        missed.append(index)
                elif modal and modal[0] <= index <= modal[1]:
                    counts["modal"] += 1
                    if value is True:
                        modal_positive.append(index)
                else:
                    counts["negative"] += 1
                    if value is True:
                        false_positive.append(index)
            observed_clearance = next((i for i, value, _ in rows if off is not None and i > off
                                       and value is not True), None)
            entry["clips"].append({**case, "counts": dict(counts), "missed": missed,
                                   "false_positive": false_positive, "modal_positive": modal_positive,
                                   "first_positive": min(positives, default=None),
                                   "first_cleared": observed_clearance, "observations": observed})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("labels", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.root, args.labels), indent=2))
