"""Build the offline nickname bank from explicitly transcribed name tiles."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from poker_ai_pro.h5_names import ASSET, name_ink, name_rect


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recordings", type=Path)
    parser.add_argument("--labels", type=Path, default=Path("poker_ai_pro_reports/name_calibration.json"))
    parser.add_argument("--heads-up-screenshot", type=Path)
    args = parser.parse_args()
    names, patches = [], {}
    records = [(args.recordings / session / "event_frames" / f"event_{index:05}.png", geometry, seats)
               for session, index, geometry, seats in json.loads(args.labels.read_text(encoding="utf-8"))]
    if args.heads_up_screenshot:
        records.append((args.heads_up_screenshot, "full", [(1, "Zoom11", 4, 14), (6, "\u4efb\u8f89", 5, 18)]))
    for path, geometry, seats in records:
        image = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
        frame = cv2.resize(image, (556, 984), interpolation=cv2.INTER_AREA)
        for seat, name, top, bottom in seats:
            x, y, right, _ = name_rect(seat, geometry)
            ink = name_ink(frame[y+top:y+bottom, x:right])
            columns = np.flatnonzero((ink > 24).sum(axis=0) >= 2)
            columns = columns[(columns >= 12) & (columns < ink.shape[1]-12)]
            center = ink.shape[1] // 2
            half_width = min(max(center-int(columns[0]), int(columns[-1])-center)+1, 43)
            patches[f"patch_{len(names)}"] = ink[:, center-half_width:center+half_width+1]
            names.append(name)
    np.savez_compressed(ASSET, names=np.array(names), **patches)


if __name__ == "__main__":
    main()
