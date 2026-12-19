"""Build H5 visual templates from explicitly labeled calibration stills."""

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from poker_ai_pro.calibration import REFERENCE_SIZE
from poker_ai_pro.h5_831 import (ASSETS, COMPACT_BASE, COMPACT_TOTAL, COMPACT_WAGERS, card_rank_patch, counter_glyph,
                                 glyph_image, gold_digits, gold_glyphs, hero_panels, white_glyphs)
from table_reader import crop, squid_color


COUNTERS = {
    "20261202_000717": {9: 3, 15: 2, 24: 1, 51: 7, 56: 6},
    "20261202_001321": {3: 6, 15: 7},
    "20261202_001821": {24: 5},
    "20261201_231316": {24: 4, 26: 4, 44: 2},
    "20261201_232726": {5: 3, 27: 8},
    "20261201_224024": {4: 6},
    "20261202_002839": {72: 8, 80: 7},
}
RANKS = {
    "20261201_235843": {2: "63"},
    "20261202_001821": {24: "6A"},
    "20261202_000717": {9: "98", 15: "24", 27: "63", 51: "JJ"},
    "20261202_000443": {3: "9A"},
    "20261202_001321": {3: "99", 15: "A8", 22: "72", 30: "24", 47: "58"},
    "20261202_002839": {1: "48", 45: "5K", 50: "8T", 64: "T3", 72: "T9"},
}
WAGERS = {
    "20261202_000717": {9: {2: "6", 3: "6", 4: "3"}},
    "20261202_001321": {15: {1: "6", 2: "87", 3: "87", 5: "87", 6: "6", 7: "3", 8: "87"}},
    "20261202_001821": {24: {9: "213"}},
    "20261202_000443": {3: {1: "3", 2: "30", 3: "30", 4: "30", 7: "6", 9: "6"}},
    "20261202_002839": {
        2: {1: "6", 2: "6", 3: "3", 9: "54"},
        3: {1: "6", 2: "6", 3: "3", 5: "54", 6: "54", 9: "54"},
        11: {1: "6", 2: "3", 8: "36", 9: "36"},
        23: {1: "3", 5: "264", 6: "48", 7: "48", 9: "6"},
        35: {2: "6", 3: "6", 4: "75", 5: "6", 6: "75", 8: "75", 9: "75"},
        37: {2: "279", 8: "279"},
        43: {2: "63", 3: "63", 6: "6", 7: "6", 8: "3"},
        60: {1: "111", 9: "498"},
        72: {1: "6", 4: "6", 5: "3", 8: "54", 9: "54"},
        74: {9: "75"},
    },
}


def normalized(path):
    with Image.open(path) as image:
        return cv2.resize(np.asarray(image.convert("RGB"))[:, :, ::-1], REFERENCE_SIZE,
                          interpolation=cv2.INTER_AREA)


def source(root, batch, event):
    return normalized(root/batch/"event_frames"/f"event_{event:05}.png")


def build(root, clipboard):
    with np.load(ASSETS, allow_pickle=False) as archive:
        data = {name: archive[name] for name in archive.files if (
            not name.startswith(("counter_", "rank_", "white_")) and "_compact_" not in name)}
    for batch, numbers in COUNTERS.items():
        for event, label in numbers.items():
            patch = counter_glyph(source(root, batch, event))
            if patch is None:
                raise ValueError(f"Counter not extracted: {batch}/{event}.")
            data[f"counter_{label}_{batch}_{event}"] = glyph_image(patch)

    def add_cards(frame, labels, source_id, allow_dim=False):
        boxes = hero_panels(frame)
        if not boxes and allow_dim:
            boxes = ((232, 744, 275, 807), (280, 744, 323, 807))
        if len(boxes) != 2:
            raise ValueError(f"Card panels not extracted for {source_id}.")
        for index, (label, box) in enumerate(zip(labels, boxes), 1):
            patch = card_rank_patch(crop(frame, box))
            if patch is None:
                raise ValueError(f"Rank not extracted: {source_id}/{index}.")
            data[f"rank_{label}_{source_id}_{index}"] = patch

    for batch, ranks in RANKS.items():
        for event, label in ranks.items():
            add_cards(source(root, batch, event), label, f"{batch}_{event}", allow_dim=event == 45)
    add_cards(normalized(clipboard), "5Q", "single_table")
    for batch, events in WAGERS.items():
        for event, bets in events.items():
            frame = source(root, batch, event)
            for seat, label in bets.items():
                digits = gold_glyphs(gold_digits(crop(frame, COMPACT_WAGERS[seat-1])))
                if len(digits) != len(label):
                    print(f"Wager training sample rejected: {batch}/{event}/{seat}")
                    continue
                for index, (digit, glyph) in enumerate(zip(label, digits)):
                    data[f"digit_{digit}_compact_{batch}_{event}_{seat}_{index}"] = glyph_image(glyph)
    white_sources = {
        "20261202_002839": {1: ("36", "27"), 2: ("96", "27"), 3: ("204", "27"),
                             11: ("108", "27"), 23: ("396", "27"), 35: ("345", "27"),
                             37: ("972", "414"), 43: ("168", "27"), 58: ("165", "165"),
                             60: ("774", "165"), 66: ("177", "177"), 72: ("150", "27"),
                             74: ("225", "150")},
        "20261202_001821": {24: ("528", "315")},
        "20261202_001321": {18: ("786", "471")},
        "20261202_000717": {51: ("711", "711")},
    }
    for batch, events in white_sources.items():
        for event, values in events.items():
            frame = source(root, batch, event)
            for region, (value, box) in enumerate(zip(values, (COMPACT_TOTAL, COMPACT_BASE))):
                glyphs = white_glyphs(crop(frame, box))
                if len(glyphs) != len(value):
                    continue
                for index, (digit, glyph) in enumerate(zip(value, glyphs)):
                    data[f"white_{digit}_{batch}_{event}_{region}_{index}"] = glyph_image(glyph)
    hero_badge = source(root, "20261201_235843", 24)[668:695, 285:311]
    data["badge_hero_compact"] = squid_color(cv2.cvtColor(hero_badge, cv2.COLOR_BGR2HSV))
    folded_hero_badge = source(root, "20261202_001821", 48)[670:695, 286:312]
    data["badge_hero_compact_folded"] = squid_color(cv2.cvtColor(folded_hero_badge, cv2.COLOR_BGR2HSV))
    for seat, batch, event, x, y in ((5, "20261201_235843", 24, 331, 130),
                                     (8, "20261202_000717", 9, 83, 359)):
        top = source(root, batch, event)[y:y+15, x:x+23]
        data[f"badge_compact_head_{seat}"] = squid_color(cv2.cvtColor(top, cv2.COLOR_BGR2HSV))
    np.savez_compressed(ASSETS, **data)
    return sorted(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sessions", type=Path)
    parser.add_argument("single_table_screenshot", type=Path)
    options = parser.parse_args()
    print(build(options.sessions, options.single_table_screenshot))
