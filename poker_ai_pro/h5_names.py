"""Position-checked nickname template matching for offline H5 evidence."""

from collections import Counter
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np


ASSET = Path(__file__).with_name("h5_name_templates.npz")
X = (278, 446, 446, 446, 324, 227, 107, 107, 107)
ROWS = {"full": (696, 526, 366, 212, 128, 128, 212, 366, 526),
        "compact": (659, 503, 347, 202, 121, 121, 202, 347, 503)}


def name_rect(seat, geometry):
    x, y = X[seat-1], ROWS[geometry][seat-1]
    return x-51, y-14, x+51, y+12


def name_ink(region):
    gray = np.min(region, axis=2)
    local = cv2.medianBlur(gray, 9)
    return cv2.subtract(gray, local)


@lru_cache(maxsize=1)
def name_templates():
    with np.load(ASSET, allow_pickle=False) as bank:
        return [(str(name), bank[f"patch_{index}"]) for index, name in enumerate(bank["names"])]


def read_names(frame, geometry, make, fields, seats=range(1, 10)):
    if geometry is None:
        return
    matches = {}
    for seat in range(1, 10):
        x, y, right, bottom = rect = name_rect(seat, geometry)
        region = frame[y:bottom, x:right]
        ink = name_ink(region)
        scores = {}
        if seat in seats and fields[f"seat.{seat}.occupied"].value is not False:
            for name, template in name_templates():
                heights, widths = template.shape
                if heights > ink.shape[0] or widths > ink.shape[1]:
                    continue
                _, score, _, (left, top) = cv2.minMaxLoc(
                    cv2.matchTemplate(ink, template, cv2.TM_CCOEFF_NORMED))
                if abs(left+widths/2-ink.shape[1]/2) <= 9 and 2 <= top <= 19:
                    scores[name] = max(score, scores.get(name, 0))
        ranked = sorted(((score, name) for name, score in scores.items()), reverse=True)
        contenders = tuple((name, round(score, 3)) for score, name in ranked[:3] if score >= .70)
        if contenders:
            fields[f"seat.{seat}.name_candidates"] = make(contenders, 0, rect, "nickname_template_candidates")
        if ranked and ranked[0][0] >= .84 and (len(ranked) == 1 or ranked[0][0]-ranked[1][0] >= .09):
            matches[seat] = ranked[0]
    repeated = Counter(name for _, name in matches.values())
    for seat in range(1, 10):
        score, name = matches.get(seat, (0., None))
        valid = name is not None and repeated[name] == 1
        fields[f"seat.{seat}.name"] = make(name if valid else None, score if valid else 0,
                                          name_rect(seat, geometry),
                                          "centered_nickname_template" if valid else
                                          "duplicate_nickname_match" if name else "nickname_unconfirmed")


def ocr_names(frame, geometry, seats):
    """Read visible labels in one OCR pass, keeping results associated with their rows."""
    import pytesseract

    if not geometry or not seats:
        return {}
    stride = 84
    canvas = np.full((len(seats)*stride, 344), 255, dtype=np.uint8)
    for index, seat in enumerate(seats):
        x, y, right, bottom = name_rect(seat, geometry)
        gray = np.min(frame[y+4:bottom-7, x:right], axis=2)
        ink = cv2.resize(gray, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        _, ink = cv2.threshold(ink, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        canvas[index*stride+12:index*stride+12+ink.shape[0], 19:19+ink.shape[1]] = ink
    try:
        data = pytesseract.image_to_data(canvas, lang="chi_sim+eng", config="--psm 6",
                                         output_type=pytesseract.Output.DICT, timeout=2)
    except (OSError, RuntimeError, pytesseract.TesseractError):
        return {}
    words = {}
    for word, confidence, top, height in zip(data["text"], data["conf"], data["top"], data["height"]):
        row = (top+height//2)//stride
        if 0 <= row < len(seats) and word.strip() and float(confidence) >= 0:
            words.setdefault(seats[row], []).append(word.strip())
    return {seat: "".join(tokens) for seat, tokens in words.items()
            if any(char.isalnum() for token in tokens for char in token)}

