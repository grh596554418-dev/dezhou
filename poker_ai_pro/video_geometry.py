"""Compare stable H5 anchors between an exact PNG and one encoded replay frame."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .audit import hash_file
from .calibration import H5_ENCODED_SIZE
from .input_size import TARGET_SIZE


ANCHORS = {
    "menu": (20, 116, 75, 164),
    "top_icons": (565, 112, 806, 165),
    "center_logo": (345, 478, 486, 628),
    "bottom_chrome": (197, 1375, 645, 1462),
}
MARGIN = 8


def match_geometry(reference, encoded):
    height, width = encoded.shape[:2]
    if reference.shape != TARGET_SIZE[::-1] or (width, height) != H5_ENCODED_SIZE:
        raise ValueError("Expected 831 x 1475 PNG and 834 x 1478 replay frame.")
    ref = cv2.resize(reference, (width, height))
    gray = cv2.cvtColor(encoded, cv2.COLOR_BGR2GRAY)
    results = {}
    for anchor, (x0, y0, x1, y1) in ANCHORS.items():
        x0, x1 = (round(x*width/TARGET_SIZE[0]) for x in (x0, x1))
        y0, y1 = (round(y*height/TARGET_SIZE[1]) for y in (y0, y1))
        search = gray[y0-MARGIN:y1+MARGIN, x0-MARGIN:x1+MARGIN]
        _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(
            search, ref[y0:y1, x0:x1], cv2.TM_CCOEFF_NORMED
        ))
        shift_x, shift_y = x-MARGIN, y-MARGIN
        results[anchor] = {"score": round(score, 4), "dx": shift_x, "dy": shift_y,
                           "matches": score >= .90 and max(abs(shift_x), abs(shift_y)) <= 2}
    enough = (results["center_logo"]["matches"] and results["bottom_chrome"]["matches"]
              and (results["menu"]["matches"] or results["top_icons"]["matches"]))
    return {"content_rect": [0, 0, width, height] if enough else None, "anchors": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--frame", required=True, type=int)
    options = parser.parse_args()
    if options.frame < 0:
        parser.error("Frame index must be non-negative.")
    cap = cv2.VideoCapture(str(options.video))
    try:
        if not cap.isOpened() or not cap.set(cv2.CAP_PROP_POS_FRAMES, options.frame):
            raise ValueError("Unable to seek to replay frame.")
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        ok, frame = cap.read()
        if not ok:
            raise ValueError("Unable to decode replay frame.")
        with Image.open(options.reference, formats=("PNG",)) as image:
            result = match_geometry(np.asarray(image.convert("L")), frame)
        result.update(video=str(options.video.resolve()), reference=str(options.reference.resolve()),
                      video_sha256=hash_file(options.video), reference_sha256=hash_file(options.reference),
                      frame=options.frame, fps=fps, frame_count=frame_count,
                      video_size=list(frame.shape[1::-1]))
        print(json.dumps(result))
        return 0 if result["content_rect"] else 2
    except (OSError, ValueError, cv2.error) as exc:
        print(json.dumps({"content_rect": None, "reason": str(exc)}))
        return 2
    finally:
        cap.release()


if __name__ == "__main__":
    raise SystemExit(main())
