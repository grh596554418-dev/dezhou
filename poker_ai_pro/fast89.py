"""Equivalent batched glyph scoring for the fixed, local H5 template banks."""
from functools import lru_cache

import cv2
import numpy as np


@lru_cache(maxsize=32)
def _bank(loader, prefixes, bet_loader):
    keys = tuple(p + "_" for p in prefixes)
    rows = [(k.split("_")[1], 0., sample)
            for k, sample in loader().items() if k.startswith(keys)]
    if bet_loader:
        rows.extend((digit, .035, sample) for color, digit, _, sample in bet_loader() if color == "bet")
    if not rows:
        return None
    rows.sort(key=lambda x: x[0])
    starts = [i for i, row in enumerate(rows) if i == 0 or row[0] != rows[i-1][0]]
    return ([rows[i][0] for i in starts], starts, np.stack([row[2] for row in rows]),
            np.array([row[1] for row in rows], dtype=np.float64))


def rank(glyph, loader, prefixes, bet_loader=None):
    bank = _bank(loader, prefixes, bet_loader)
    if bank is None:
        return []
    labels, starts, samples, penalty = bank
    # Preserve the scalar reader's float32 mean, followed by float64 scaling.
    distances = np.abs(samples-glyph).mean(axis=(1,2)).astype(np.float64)/255 + penalty
    best = np.minimum(np.minimum.reduceat(distances, starts), 1.)
    return sorted(zip(best.tolist(), labels))


def _supported(region, value):
    """Verify every stroke against a separate white-digit template bank."""
    from .h5_831 import glyph_image, templates, column_glyphs

    digits = str(value)
    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    accepted = 0
    for level in (170, 180, 155, 190):
        mask = cv2.inRange(gray, level, 255)
        glyphs = column_glyphs(mask, height_range=(8, 15), width_range=(2, 10), area_range=(10, 90))
        if (len(glyphs) != len(digits) or
                sum(cv2.countNonZero(g) for _, _, g in glyphs) != cv2.countNonZero(mask)):
            continue
        for (_, _, glyph), digit in zip(glyphs, digits):
            scores = rank(glyph_image(glyph), templates, ("white",))
            if not any(label==digit and distance <= .22 and distance-scores[0][0] <= .05
                       for distance, label in scores):
                break
        else:
            accepted += 1
            if accepted == 2:
                return True
    return False


def compact_pair(frame, total_rect, base_rect, candidates):
    """Read both original plates independently before checking the whole pot.

    Restrict to the compact geometry. A plate reading alone, a partial match
    or a value derived by subtraction never bypasses the existing OCR.
    """
    from .h5_831 import crop, reconcile_wagers
    from .h5_stacks import plate_value

    if len(candidates) != 9 or not all(candidates):
        return None
    x, y, right, bottom = total_rect
    total = plate_value(crop(frame,(x+15,y-3,right-15,bottom+3)))
    if total is None:
        total = plate_value(crop(frame,(x+19,y-3,right-19,bottom+3)))
    if type(total) is not int or total <= 0:
        return None
    base_region = crop(frame, base_rect)
    base = plate_value(base_region)
    if base is None:
        x, y, right, bottom = base_rect
        base = plate_value(crop(frame,(x,y-3,right,bottom-3)))
    if (type(base) is not int or base <= 0 or
            reconcile_wagers(total, base, candidates) is None or
            not _supported(crop(frame, total_rect), total) or not _supported(base_region, base)):
        return None
    return total, base
