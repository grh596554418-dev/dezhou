"""Resolve OCR over-segmentation only from complete compact pot digits."""
import cv2
import numpy as np

from . import h5_831 as h5
from .calibration import REFERENCE_SIZE
from .h5_stacks import plate_value
from .observation import Field


def _digits(mask):
    glyphs = h5.column_glyphs(mask, height_range=(8, 15), width_range=(2, 10), area_range=(10, 90))
    if not glyphs or sum(cv2.countNonZero(g) for _, _, g in glyphs) != cv2.countNonZero(mask):
        return None
    result = []
    for _, _, glyph in glyphs:
        scores = h5.rank_distances(h5.glyph_image(glyph), "white")
        if len(scores) < 2 or scores[0][0] > .18 or scores[1][0]-scores[0][0] < .037:
            return None
        result.append(scores[0][1])
    return "".join(result)


def confirm_total(frame, proposed, original):
    """Check a balanced proposal without using the wagers to infer any digit."""
    if (type(original) is not int or type(proposed) is not int or original <= 0 or proposed <= 0
            or len(str(original)) <= len(str(proposed))):
        return False
    return _shorter_read(frame, original) == proposed


def withhold_conflict(frame, geometry, fields):
    """A contradictory display cannot be promoted when another amount is covered."""
    current = fields.get("pot.total")
    if (geometry == "compact" and current is not None and current.reason == "visible_numeric_display"
            and 0 <= current.confidence < .88 and type(current.value) is int and current.value > 0):
        other = _shorter_read(frame, current.value)
        if other is not None:
            fields["money85.original.pot.total"] = current
            fields["money91.alternate.pot.total"] = Field(other, 0., current.roi, "unreconciled_pot_glyphs")
            fields["pot.total"] = Field(None, 0., current.roi, "unresolved_digit_conflict")
    return fields


def _shorter_read(frame, original):
    if not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or frame.shape != (*REFERENCE_SIZE[::-1], 3):
        return None
    x, y, right, bottom = h5.COMPACT_TOTAL
    region = h5.crop(frame, h5.COMPACT_TOTAL)
    if h5.white_number_supports(region, original):
        return None
    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    # Both shifted plates must contain the complete visible line. A matching
    # substring after losing an outside digit must never replace the full read.
    left, top, width, height = cv2.boundingRect(cv2.inRange(gray, 130, 255))
    if left < 19 or left+width > gray.shape[1]-19 or top == 0 or top+height == gray.shape[0]:
        return None
    plates = [plate_value(h5.crop(frame, (x+inset, y-3, right-inset, bottom+3))) for inset in (15, 19)]
    proposed = plates[0]
    if (type(proposed) is not int or proposed <= 0 or proposed != plates[1]
            or len(str(proposed)) >= len(str(original))):
        return None
    # Tesseract occasionally inserts a digit between touching strokes. Read
    # the original full line with an independent white-glyph bank. Count
    # distinct complete binary masks, not repeated thresholds with equal pixels.
    matches = 0
    for level in np.unique(gray):
        if not 150 <= level <= 190:
            continue
        value = _digits(cv2.inRange(gray, int(level), 255))
        if value is not None:
            if value != str(proposed):
                return None
            matches += 1
    return proposed if matches >= 2 else None
