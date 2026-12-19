"""Replay manual 000443 action-window labels and the existing no-hero regression."""

import argparse
from collections import Counter
import json
from pathlib import Path

from poker_ai_pro.audit import hash_file
from poker_ai_pro.inspection import offline_frames
from poker_ai_pro.state import StateTracker
from poker_ai_pro.vision import LegacyVision


# Inclusive decoded frame ranges. Early animation frames are excluded from the expected positives.
CASES = (
    ("preflop_call_window", 100, 185, 119, 163),
    ("flop_check_window", 190, 240, 199, 226),
    ("preflop_fold_window", 990, 1050, 1026, 1036),
)


def observations(path, start, stop, rect, *, include_state=False):
    reader = LegacyVision("h5-831", content_rect=rect)
    reader.ocr_available = False
    frames = offline_frames(path, start, 1)
    tracker = StateTracker() if include_state else None
    try:
        for index, stamp, image, name, _ in frames:
            with image:
                if index > stop:
                    break
                result = reader.read(image, f"{name}:{index}", str(path), stamp)
                field = result.fields.get("hero.to_act")
                row = (index, field.value if field else None, field.reason if field else result.status)
                if tracker is not None:
                    state = tracker.apply(result)
                    row += (state.status, state.hero_to_act)
                yield row
    finally:
        frames.close()


def evaluate(video, regression):
    checks = []
    for name, first, last, on, off in CASES:
        rows = list(observations(video, first, last, (0, 0, 834, 1478)))
        if len(rows) != last-first+1:
            raise ValueError(f"Missing frames in {name}.")
        expected = [item for item in rows if on <= item[0] <= off]
        positive = [index for index, flag, _ in rows if flag is True]
        first_prediction = min(positive, default=None)
        after_close = next((index for index, flag, _ in rows if index > off and flag is not True), None)
        checks.append({"name": name, "window": [first, last], "labeled_true": [on, off],
                       "true_frames": len(expected), "misses": [idx for idx, flag, _ in expected if flag is not True],
                       "false_positives": [idx for idx in positive if not on <= idx <= off],
                       "first_true": first_prediction, "first_cleared": after_close,
                       "observations": rows})
    negatives = list(observations(regression, 0, 52, None))
    if len(negatives) != 53:
        raise ValueError("Expected all 53 no-hero regression frames.")
    return {"video": str(video), "video_sha256": hash_file(video), "fps": 10,
            "analysis_mode": "frame observations only; numeric OCR disabled",
            "cases": checks, "negative_source": str(regression),
            "negative_regression": dict(Counter(str(row[1]) for row in negatives))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("regression", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.video, args.regression), indent=2))
