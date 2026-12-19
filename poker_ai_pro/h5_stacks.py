"""Read stack plates in the two calibrated 831x1475 H5 table variants."""

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .roi85 import CACHE
from table_reader import crop


STACK_ASSETS = Path(__file__).with_name("h5_stack_templates.npz")
CENTERS = {
    "compact": ((278, 845), (441, 583), (441, 431), (441, 283), (325, 201),
                (229, 201), (112, 283), (112, 431), (112, 583)),
    "full": ((278, 781), (455, 610), (455, 449), (455, 292), (328, 210),
             (228, 210), (103, 292), (103, 449), (103, 610)),
}
LEVELS = (.42, .52, .62, .69)


def stack_boxes(geometry, *, lower_hero=False):
    centers = CENTERS.get(geometry, ())
    if geometry == "full" and lower_hero:
        centers = ((278, 888), *centers[1:])
    return [(x-29, y-11, x+30, y+12) for x, y in centers]


def _plate(region):
    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    background, high = np.percentile(gray[4:-4, 6:-6], (50, 98))
    return gray, background, high


def stack_glyphs(region, level):
    gray, background, high = _plate(region)
    if high-background < 32:
        return ()
    return _glyphs(gray, round(background+level*(high-background)))


def _glyphs(gray, cutoff):
    mask = cv2.inRange(gray, cutoff, 255)
    mask[:3] = 0
    mask[-3:] = 0
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    found = [(int(x), int(y), ((labels[y:y+h, x:x+w] == i).astype(np.uint8)*255))
             for i, (x, y, w, h, area) in enumerate(stats[1:], 1)
             if 9 <= h <= 15 and 2 <= w <= 11 and 11 <= area <= 110]
    found.sort(key=lambda part: part[0])
    if not 1 <= len(found) <= 6:
        return ()
    xs = [x for x, _, _ in found]
    ys = [y for _, y, _ in found]
    widths = [glyph.shape[1] for _, _, glyph in found]
    if (max(ys)-min(ys) > 3 or abs((xs[0]+xs[-1]+widths[-1])/2-gray.shape[1]/2) > 6.5
            or any(not 0 <= right-left-w <= 5 for left, right, w in zip(xs, xs[1:], widths))):
        return ()
    return tuple(glyph for _, _, glyph in found)


@lru_cache(maxsize=1)
def stack_templates():
    with np.load(STACK_ASSETS, allow_pickle=False) as asset:
        grouped = {}
        for name in asset.files:
            digit = name.split("_")[0]
            grouped.setdefault(digit, []).append(asset[name].reshape(-1))
    return {digit: np.unique(np.stack(rows), axis=0) for digit, rows in grouped.items()}


@lru_cache(maxsize=1)
def _stack_bank():
    """Group all 16x24 masks for a single exact L1 reduction per glyph."""
    templates = stack_templates()
    samples = np.concatenate(tuple(templates.values()))
    ink = samples[:, 16:].astype(np.uint8)
    if not np.array_equal(ink, samples[:, 16:]):
        raise ValueError("Expected byte-valued stack masks")
    offsets = np.cumsum([0, *(len(rows) for rows in templates.values())])[:-1]
    return ink, samples[:, 0].copy(), offsets, tuple(templates)


def _scores(pixels, height, width):
    ink, ratios, offsets, digits = _stack_bank()
    region = np.frombuffer(pixels, dtype=np.uint8).reshape(height, width)
    image = cv2.resize(region, (16, 24), interpolation=cv2.INTER_LINEAR).reshape(1, -1)
    gap = cv2.absdiff(ink, np.broadcast_to(image, ink.shape))
    # 384*255 fits exactly in float32. Retain the original two divisions,
    # per-template aspect penalty and minimum for each distinct digit.
    distances = cv2.reduce(gap, 1, cv2.REDUCE_SUM, dtype=cv2.CV_32F).ravel()/image.size/255
    best = np.minimum.reduceat(distances + .25*np.abs(ratios - width/height), offsets)
    return sorted(zip(best.tolist(), digits))


@lru_cache(maxsize=4096)
def classify_glyph(pixels, height, width):
    best, runner_up, *_ = _scores(pixels, height, width)
    return best[1] if best[0] <= .21 and runner_up[0]-best[0] >= .037 else None


def match_stack(glyphs):
    digits = [classify_glyph(glyph.tobytes(), *glyph.shape) for glyph in glyphs]
    if not digits or None in digits or (digits[0] == "0" and len(digits) > 1):
        return None
    return int("".join(digits))


def _reader(region):
    # All cutoffs are derived from exactly the same pixels. Do not recalculate
    # percentiles, connected components or a failed match for duplicate cutoffs.
    gray, background, high = _plate(region)
    seen = {}

    def read(level):
        if high-background < 32:
            return match_stack(())
        cutoff = round(background+level*(high-background))
        if cutoff not in seen:
            seen[cutoff] = match_stack(_glyphs(gray, cutoff))
        return seen[cutoff]

    return read, high


def stack_value(region, levels=LEVELS):
    return _stack_value(_reader(region)[0], levels)


def _stack_value(read, levels):
    readings = [read(level) for level in levels]
    confirmed = {value for value in readings if value is not None}
    if confirmed:
        widest = max(len(str(value)) for value in confirmed)
        full_reads = {value for value in confirmed if len(str(value)) == widest}
        if len(full_reads) == 1:
            value = full_reads.pop()
            if readings.count(value) >= 2:
                return value
            # Corroborate a single full-width reading without voting away a conflict.
            extra = [read(level) for level in (.36, .47, .57) if level not in levels]
            if extra.count(value) >= 2 and all(
                number is None or number == value or len(str(number)) < widest for number in extra
            ):
                return value
    return None


def plate_value(region, levels=LEVELS):
    levels = tuple(levels)
    context = (levels, stack_value, stack_glyphs, match_stack, classify_glyph)
    return CACHE.read("stack", (region,), context, lambda: _plate_value(region, levels))


def _plate_value(region, levels):
    read, high = _reader(region)
    value = _stack_value(read, levels)
    if value is not None:
        return value
    dim = high < 145
    # Dim text and narrow strokes may break at the higher cutoffs.
    # Require identical complete digits across the lower range.
    cutoffs = (.28, .32, .36) if dim else (.28, .32, .36, .42, .47, .52)
    reads = [read(level) for level in cutoffs]
    return reads[0] if len(set(reads)) == 1 else None


COMPACT_STACK_SHIFT = {1: -2, 5: 0, 7: -3, 8: -5}


def shifted_compact_stack(frame, seat, rect):
    offset = COMPACT_STACK_SHIFT.get(seat)
    if offset is None:
        return None
    x, y, right, bottom = rect
    left = plate_value(crop(frame, (x-2, y+offset, right-2, bottom+offset)))
    measured_right = plate_value(crop(frame, (x+2, y+offset, right+2, bottom+offset)))
    if left is not None and left == measured_right and left >= 1000:
        return left, (x, y+offset, right, bottom+offset)
    if seat == 5:
        readers = [_reader(crop(frame, (x+dx,y,right+dx,bottom)))[0] for dx in (-5,5)]
        groups = [[read(level) for level in (.56,.58,.60,.64,.66)] for read in readers]
        confirmed = {amount for group in groups for amount in group if amount is not None}
        if len(confirmed)==1:
            amount = confirmed.pop()
            if amount>=1000 and all(group.count(amount)>=3 for group in groups):
                return amount, rect
    if seat == 7:
        reads = {plate_value(crop(frame, (x+dx, y+dy, right+dx, bottom+dy)))
                 for dy in (-5, -4) for dx in (-2, 2)}
        if len(reads) == 1:
            amount = reads.pop()
            if amount is not None and amount >= 1000:
                return amount, (x, y-4, right, bottom-4)
    return None


def read_stacks(frame, geometry, make, fields, *, lower_hero=False):
    rectangles = stack_boxes(geometry, lower_hero=lower_hero)
    levels = (.36, .42, .52, .62) if lower_hero else LEVELS
    for seat in range(1, 10):
        roi = rectangles[seat-1] if rectangles else (0, 0, 556, 984)
        value = plate_value(crop(frame, roi), levels) if rectangles else None
        offset = {("compact", 5): -4, ("compact", 6): -4,
                  ("full", 4): 2, ("full", 7): 2}.get((geometry, seat))
        if value is None and offset is not None:
            x, y, right, bottom = roi
            shifted = (x, y+offset, right, bottom+offset)
            left = stack_value(crop(frame, (x-2, y+offset, right-2, bottom+offset)))
            right_value = stack_value(crop(frame, (x+2, y+offset, right+2, bottom+offset)))
            if left is not None and left == right_value:
                value, roi = left, shifted
        if value is None and geometry=="compact":
            if adjusted := shifted_compact_stack(frame, seat, roi):
                value, roi = adjusted
        fields[f"seat.{seat}.stack"] = make(value, .90 if value is not None else 0, roi,
                                           "stack_plate_glyphs_agree" if value is not None else
                                           "stack_plate_unconfirmed")
        fields[f"seat.{seat}.occupied"] = make(True if value is not None else None,
                                              .90 if value is not None else 0, roi,
                                              "stack_visible" if value is not None else "seat_unconfirmed")
