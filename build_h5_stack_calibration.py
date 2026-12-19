"""Build the stack glyph bank from manually transcribed screenshots."""

import argparse
import json
from pathlib import Path

import numpy as np

from build_h5_831_calibration import source
from poker_ai_pro.h5_831 import glyph_image, table_geometry
from poker_ai_pro.h5_stacks import LEVELS, STACK_ASSETS, stack_boxes, stack_glyphs
from table_reader import crop


def build(root, labels):
    result = {}
    for row in json.loads(labels.read_text(encoding="ascii"))["cases"]:
        frame = source(root, row["session"], row["event_png"])
        boxes = stack_boxes(table_geometry(frame))
        for seat, value in row["stacks"].items():
            for level in LEVELS:
                glyphs = stack_glyphs(crop(frame, boxes[int(seat)-1]), level)
                if len(glyphs) != len(str(value)):
                    print("skipped template", row["session"], row["event_png"], seat, level)
                    continue
                for index, (digit, glyph) in enumerate(zip(str(value), glyphs)):
                    sample = np.vstack((np.full((1, 16), glyph.shape[1]/glyph.shape[0], dtype=np.float32),
                                        glyph_image(glyph)))
                    key = (f"{digit}_{row['session']}_{row['event_png']}_{seat}_{index}_{level}")
                    result[key] = sample
    if {key[0] for key in result} != set("0123456789"):
        raise ValueError("All ten stack digits require at least one reference.")
    np.savez_compressed(STACK_ASSETS, **result)
    print("wrote",len(result),"stack glyphs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sessions", type=Path)
    parser.add_argument("labels", type=Path)
    args = parser.parse_args()
    build(args.sessions, args.labels)
