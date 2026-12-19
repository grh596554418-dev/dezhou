"""Second look at joined compact H5 wager digits. One frame, no temporal inference."""
from collections import Counter
from math import prod

import cv2
import numpy as np

from . import h5_831 as h5
from . import replay_evidence as evidence
from .calibration import REFERENCE_SIZE
from .h5_stacks import plate_value
from .observation import Field
from .vision import felt_fraction


def _read(region):
    """Return one independently read value and alternatives that can veto it."""
    red = region[:, :, 2]
    if not np.any(red >= 140):
        # A dim, covered or partly visible rectangle does not establish zero.
        return (0, {0}) if felt_fraction(region) == 1. else None
    if felt_fraction(region) < .77:
        return None
    # A visible chip has blue/white edge strokes beside the gold amount.
    blue = (red >= 140) & (region[:, :, 0].astype(np.int16)-red >= 20)
    bright = cv2.inRange(red, 140, 255)
    tall = [(x, x+w) for x, _, w, h, _ in cv2.connectedComponentsWithStats(bright)[2][1:] if h >= 8]
    if not tall:
        return None
    left, right = min(x for x, _ in tall), max(r for _, r in tall)
    if (left == 0 or right == region.shape[1]
            or max(blue[:, :left].sum(), blue[:, right:].sum()) < 6):
        return None
    # Preserve the full footprint. A threshold that loses either end (or
    # a narrow internal digit) cannot vote for a shorter number.
    masks = {}
    for threshold in range(140, 191, 5):
        mask = evidence.compressed_wager_mask(region, threshold=threshold)
        x, y, w, h = cv2.boundingRect(mask)
        if (abs(x-left) <= 2 and abs(x+w-right) <= 2 and y and y+h < region.shape[0]
                and all(mask[:, l:r].any() for l, r in tall)):
            masks[mask.tobytes()] = mask
    width = max((len(h5.gold_glyphs(m)) for m in masks.values()), default=0)
    if not 1 <= width <= 6:
        return None
    strict, votes = set(), Counter()
    for mask in masks.values():
        if len(h5.gold_glyphs(mask)) != width:
            continue
        value = evidence.match_digits(mask, compact=True)
        if value is not None:
            strict.add(value)
        votes.update(evidence.compact_wager_options(mask))
    if len(strict) != 1:
        return None
    amount = next(iter(strict))
    if (not amount or len(str(amount)) != width or votes[amount] < 3 or votes[amount]*2 <= len(masks)
            or any(n >= votes[amount] for v, n in votes.items() if v != amount)):
        return None
    return amount, set(votes)


def recover(frame, geometry, fields):
    """Require two pot readers, nine known seats and visible, unique wager evidence."""
    def known(key):
        field = fields.get(key, Field())
        return field.value if field.confidence >= .78 else None

    if (geometry != "compact" or known("hero.to_act") is not True
            or not isinstance(frame, np.ndarray) or frame.dtype != np.uint8
            or frame.shape != (*REFERENCE_SIZE[::-1], 3)
            or any(known(f"seat.{s}.occupied") is not True or known(f"seat.{s}.not_dealt") is True
                   for s in range(1, 10)) or known("hand.settlement_banner") is True):
        return None
    total, base = known("pot.total"), known("pot.collected")
    if type(total) is not int or type(base) is not int or not 0 <= base < total:
        return None
    for expected, rect in ((total, h5.COMPACT_TOTAL), (base, h5.COMPACT_BASE)):
        region = h5.crop(frame, rect)
        if (evidence.white_number(region) != expected or plate_value(region) != expected
                or h5.white_number(region) not in (None, expected)):
            return None
    if any(evidence.undealt_overlays(frame, geometry)):
        return None
    readings = [_read(h5.crop(frame, rect)) for rect in h5.COMPACT_WAGERS]
    if any(r is None for r in readings):
        return None
    values, options = zip(*readings)
    # The pot is a veto only. No seat receives an inferred residual amount.
    if (sum(values)+base != total or prod(len(row) for row in options) > 4096
            or h5.reconcile_wagers(total, base, options) != values):
        return None
    return total, base, values
