"""Card, money and squid evidence for the 831x1475 H5 table geometry."""

from functools import lru_cache
import os
from itertools import product
from pathlib import Path

import cv2
import numpy as np
import pytesseract
import table_reader

from .roi85 import CACHE
from .fast89 import rank as batch_rank, compact_pair

from table_reader import BASE, TOTAL, crop, digit_templates, read_fields, squid_color


WAGERS = ((330, 708, 375, 727), (350, 557, 401, 577), (350, 395, 401, 418),
          (350, 242, 401, 264), (323, 219, 377, 242), (218, 219, 268, 242),
          (152, 242, 203, 264), (152, 395, 203, 418), (152, 557, 203, 578))
COMPACT_WAGERS = ((324, 674, 371, 697), (348, 531, 399, 552), (348, 378, 399, 400),
                  (348, 231, 399, 253), (317, 212, 372, 233), (216, 212, 274, 233),
                  (149, 231, 202, 253), (149, 378, 202, 400), (149, 531, 202, 552))
COMPACT_TOTAL = (244, 250, 313, 267)
COMPACT_BASE = (263, 278, 312, 298)
BADGES = ((283, 704), (455, 535), (456, 375), (456, 221), (334, 135),
          (196, 135), (74, 221), (74, 375), (74, 535))
COMPACT_BADGES = ((286, 668), (451, 512), (451, 359), (451, 211), (334, 128),
                  (198, 127), (80, 211), (80, 359), (80, 512))
# Offsets from the avatar corner to the exposed squid head, outside avatar art.
SQUID_HEAD_OFFSETS = {
    "compact": ((15, 4), (11, 1), (11, 1), (11, 2), (11, 3),
                (2, 4), (4, 2), (4, 1), (4, 1)),
    "full": ((15, 2), (17, 1), (15, 1), (16, 1), (15, 1),
             (1, 1), (0, 1), (0, 1), (0, 1)),
}
COUNTER = (69, 66, 99, 94)
COUNTER_ICON = (56, 68, 91, 108)
HERO_AREA = (218, 728, 337, 872)
ASSETS = Path(__file__).with_name("h5_831_templates.npz")
BOARD_X = (158, 206, 254, 302, 350)


@lru_cache(maxsize=1)
def templates():
    with np.load(ASSETS, allow_pickle=False) as data:
        return dict(data.items())


@lru_cache(maxsize=1)
def board_rank_templates():
    with np.load(Path(__file__).with_name("replay_cues.npz"), allow_pickle=False) as data:
        return [(key.split("_")[1], data[key]) for key in data.files if key.startswith("board_")]


def table_geometry(frame):
    """Lock the pot ribbon against both visible horizontal edges."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    strip = np.concatenate((gray[:, 243:257], gray[:, 302:315]), axis=1)
    bands = np.median(strip, axis=1)
    matches = []
    for name, top, bottom in (("compact", 249, 268), ("full", 259, 280)):
        roof = float(np.mean(bands[top-3:top]) - np.mean(bands[top+1:top+5]))
        floor = float(np.mean(bands[bottom+1:bottom+4]) - np.mean(bands[bottom-4:bottom-1]))
        if min(roof, floor) >= 16:
            matches.append(name)
    return matches[0] if len(matches) == 1 else None


def card_rank_patch(image):
    strip = image[3:30, 3:30]
    gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
    ink = (gray < .72 * np.percentile(gray, 80)).astype(np.uint8)*255
    x, y, w, h = cv2.boundingRect(ink)
    if not (5 <= w <= 24 and 13 <= h <= 24 and x+w < strip.shape[1]):
        return None
    return glyph_image(ink[y:y+h, x:x+w])


def card_suit(image):
    patch = image[32:59, 5:40]
    dark = patch[np.min(patch, axis=2) < 145]
    if len(dark) < 55:
        return None
    b, g, r = np.median(dark, axis=0)
    if r-max(b, g) > 45:
        return "h"
    if b-max(g, r) > 38:
        return "d"
    if g-max(b, r) > 35:
        return "c"
    return "s" if max(b, g, r) < 105 and max(b, g, r)-min(b, g, r) < 25 else None


def board_suit239(card):
    """A moving red card back can outvote the exposed suit on four-color cards."""
    suit = card_suit(card)
    if suit != "h":
        return suit

    def ink(region):
        b,g,r = cv2.split(region.astype(np.int16))
        high = np.maximum(np.maximum(b,g),r)
        low = np.minimum(np.minimum(b,g),r)
        return {"s":(high<105)&(high-low<25), "d":b-np.maximum(g,r)>38,
                "c":g-np.maximum(b,r)>35, "h":r-np.maximum(b,g)>45}

    rank = ink(card[3:30,3:30])
    other = [key for key in "sdc" if rank[key].sum()>=80]
    if len(other)!=1 or rank["h"].sum()>20:
        return suit
    lower = ink(card[32:59,5:40])
    # No correction on the rank colour alone. Both separate areas must
    # show the same ink, and the red object must be a substantial overlay.
    if lower["h"].sum()>=100 and lower[other[0]].sum()>=80:
        return other[0]
    return None


def hero_panels(frame, *, dim=False):
    area = crop(frame, HERO_AREA)
    minimum = np.min(area, axis=2)
    if dim:
        mask = ((minimum >= 65) & (np.max(area, axis=2)-minimum <= 25)).astype(np.uint8)
    else:
        mask = (minimum > 180).astype(np.uint8)
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    found = [(x+HERO_AREA[0], y+HERO_AREA[1], x+w+HERO_AREA[0], y+h+HERO_AREA[1])
             for x, y, w, h, count in stats[1:] if 40 <= w <= 49 and 59 <= h <= 72 and count > 1450]
    if len(found) != 2:
        return ()
    left, right = sorted(found)
    if abs(left[1]-right[1]) > 2 or not 45 <= right[0]-left[0] <= 54:
        return ()
    return (left, right)



def confident_rank(scores):
    if len(scores) >= 2 and scores[0][0] <= .18 and scores[1][0]-scores[0][0] >= .052:
        return scores[0][1]


def open_three(rank, original, expanded):
    """Corroborate a bright 3 when only a closed-loop 8 is competitive."""
    if len(original)<2 or len(expanded)<2:
        return None
    if ([label for _,label in original[:2]]!=["3","8"]
            or [label for _,label in expanded[:2]]!=["3","8"]
            or original[0][0]>.13 or original[1][0]-original[0][0]<.035):
        return None
    contours, hierarchy = cv2.findContours((rank>=128).astype(np.uint8),
                                          cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None or len(contours)!=1 or hierarchy[0,0,3]!=-1:
        return None
    return "3"


def hero_card_backs(frame):
    """Two aligned red card faces in the fixed Hero dealing region."""
    b,g,r=cv2.split(crop(frame,HERO_AREA).astype(np.int16))
    mask=((r>=105)&(r-g>=38)&(r-b>=25)).astype(np.uint8)
    _,_,stats,_=cv2.connectedComponentsWithStats(mask)
    found=sorted((x,y,w,h) for x,y,w,h,area in stats[1:]
                 if 36<=w<=47 and 53<=h<=68 and area>=1400)
    return bool(len(found)==2 and abs(found[0][1]-found[1][1])<=2
                and 45<=found[1][0]-found[0][0]<=54)

def hero_cards(frame, make, fields, *, panels=None):
    if panels is None:
        panels = hero_panels(frame)
    dim = not panels
    if dim:
        panels = hero_panels(frame, dim=True)
    values = []
    for rect in panels:
        card = crop(frame, rect)
        if dim:
            face = np.percentile(np.min(card, axis=2), 80)
            card = np.clip(card.astype(np.float32)*(242/face), 0, 255).astype(np.uint8)
        rank = card_rank_patch(card)
        suit = card_suit(card)
        value = None
        if rank is not None and suit:
            original_scores = rank_distances(rank, "rank")
            expanded_scores = rank_distances(rank, ("rank", "hero"))
            original = confident_rank(original_scores)
            expanded = confident_rank(expanded_scores)
            if original is None or expanded is None or original==expanded:
                accepted = original or expanded
                if accepted is None and not dim:
                    accepted = open_three(rank, original_scores, expanded_scores)
                value = accepted+suit if accepted else None
        values.append((rect, value))
    if len(values) != 2 or (values[0][1] is not None and values[0][1] == values[1][1]):
        values = [(HERO_AREA, None), (HERO_AREA, None)]
    for index, (rect, value) in enumerate(values, 1):
        fields[f"hero.{index}"] = make(
            value, (0.72 if dim else .90) if value else 0, rect,
            ("dim_face_rank_and_suit" if dim else "bright_face_rank_and_suit")
            if value else "hero_face_unconfirmed")


def _compact_loop_rank(rank, scores):
    """Resolve only close 6/5 and 8/6 pairs using the same visible glyph."""
    if len(scores) < 2 or rank.shape != (24, 16):
        return None
    (distance, label), (runner_up, other) = scores[:2]
    if ((label, other) not in (("6", "5"), ("8", "6"))
            or distance > .15 or runner_up - distance < .015):
        return None
    # Separate compact-font samples are stored under "hero". Compare
    # templates only, never the player's cards or previous observations.
    alternate = rank_distances(rank, "hero")
    if (len(alternate) < 2 or alternate[0][1] != label or alternate[0][0] > .085
            or alternate[1][0] - alternate[0][0] < .03):
        return None
    # A single dark component, with one lower counter (6) or two stacked
    # counters (8). Require the same structure on both sides of mid-grey.
    count = 1 if label == "6" else 2
    for threshold in (100, 160):
        contours, hierarchy = cv2.findContours((rank >= threshold).astype(np.uint8),
                                             cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hierarchy is None or len(contours) != count + 1:
            return None
        holes = [c for c, parent in zip(contours, hierarchy[0, :, 3]) if parent >= 0]
        if len(holes) != count or any(cv2.contourArea(c) < 15 for c in holes):
            return None
        boxes = sorted((cv2.boundingRect(c) for c in holes), key=lambda box: box[1])
        x, y, w, h = boxes[-1]
        if not (9 <= y <= 13 and 18 <= y+h <= 23 and 6 <= x+w/2 <= 10):
            return None
        if label == "8":
            x, y, w, h = boxes[0]
            if not (1 <= y <= 5 and 8 <= y+h <= 11 and 6 <= x+w/2 <= 10):
                return None
    return label


def _ink_rank246(card, suit):
    """Isolate coloured ink independently of the luminance-based rank crop."""
    if not (40<=card.shape[1]<=46 and 60<=card.shape[0]<=67):
        return None
    b,g,r = cv2.split(card.astype(np.int16))
    inks = {"h":r-np.maximum(b,g)>70, "d":b-np.maximum(r,g)>55,
            "c":g-np.maximum(b,r)>50, "s":(np.maximum.reduce((r,g,b))<100)&(np.ptp(card,axis=2)<25)}
    if suit not in inks or inks[suit][32:59,5:40].sum()<200:
        return None
    if any(ink[:30,:30].sum()>20 or ink[32:59,5:40].sum()>40
           for key,ink in inks.items() if key!=suit):
        return None
    mask = inks[suit][:30,:30].astype(np.uint8)
    x,y,w,h = cv2.boundingRect(mask)
    if not (3<=x<=9 and 3<=y<=8 and 8<=w<=20 and 18<=h<=24
            and x+w<30 and y+h<30 and mask.sum()>=90):
        return None
    return glyph_image(mask[y:y+h,x:x+w]*255)


def _closed_six246(card,suit,rank,scores):
    """Close 6/5 pair only. Both segmentations must have a single lower counter."""
    if (len(scores)<2 or [k for _,k in scores[:2]]!=["6","5"]
            or scores[0][0]>.13 or scores[1][0]-scores[0][0]<.03):
        return False
    ink = _ink_rank246(card,suit)
    if ink is None:
        return False
    alt = rank_distances(ink,"hero")
    if not alt or alt[0][1]!="6" or alt[0][0]>.10 or len(alt)<2 or alt[1][0]-alt[0][0]<.05:
        return False
    for glyph in (rank,ink):
        for threshold in (100,160):
            contours,tree = cv2.findContours((glyph>=threshold).astype(np.uint8),
                                             cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
            if len(contours)!=2 or tree[0,1,3]!=0 or cv2.contourArea(contours[1])<25:
                return False
            x,y,w,h = cv2.boundingRect(contours[1])
            if not (9<=y<=13 and 18<=y+h<=23 and 6<=x+w/2<=10):
                return False
    return True


def board_cards(frame, geometry, make, fields, *, fallback=None):
    top = 425 if geometry == "full" else 408
    values = []
    faces = []
    closed_sixes = set()
    fields.pop("board.verified246",None)
    covered = set()
    for x in BOARD_X:
        rect = (x-2, top-3, x+48, top+71)
        roi = crop(frame, rect)
        mask = (np.min(roi, axis=2) > 180).astype(np.uint8)
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        panels = [(dx, dy, w, h) for dx, dy, w, h, area in stats[1:]
                  if 38 <= w <= 49 and 57 <= h <= 71 and area >= 1200]
        value = None
        if len(panels) == 1:
            dx, dy, w, h = panels[0]
            card = roi[dy:dy+h, dx:dx+w]
            rank = card_rank_patch(card)
            suit = board_suit239(card)
            faces.append((card,suit))
            if not suit and card_suit(card)=="h":
                covered.add(rect)
            if rank is not None and suit:
                best = {label: distance for distance, label in rank_distances(rank, "rank")}
                for label, template in board_rank_templates():
                    distance = float(np.abs(rank-template).mean())/255
                    best[label] = min(best.get(label, 1), distance)
                scores = sorted((distance, label) for label, distance in best.items())
                if len(scores) >= 2 and scores[0][0] <= .24 and scores[1][0]-scores[0][0] >= .035:
                    value = scores[0][1]+suit
                elif geometry == "compact":
                    corroborated = _compact_loop_rank(rank, scores)
                    if corroborated:
                        value = corroborated+suit
                    elif _closed_six246(card,suit,rank,scores):
                        value = "6"+suit
                        closed_sixes.add(value)
        else:
            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            felt = cv2.inRange(hsv, (65, 75, 40), (107, 255, 220))
            if cv2.countNonZero(felt) >= .77*felt.size:
                value = False
        values.append((rect, value))

    if fallback is not None and any(value is None for _, value in values):
        fallback()
    for index, (rect, value) in enumerate(values, 1):
        if rect in covered:
            fields[f"board.{index}"] = make(None, 0, rect, "board_suit_occluded")
        elif value is not None:
            fields[f"board.{index}"] = make(value, .88, rect, "h5_board_face_or_clear_slot")
    cards = [field.value for key, field in fields.items() if key.startswith("board.")
             and isinstance(field.value, str)]
    if len(set(cards)) != len(cards):
        for index, (rect, _) in enumerate(values, 1):
            fields[f"board.{index}"] = make(None, 0, rect, "duplicate_board_card")
    elif (geometry=="compact" and len(faces)==len(cards) and len(cards) in (3,5)
          and [v for _,v in values]==cards+[False]*(5-len(cards)) and not covered):
        for (card,suit),value in zip(faces,cards):
            if value in closed_sixes:
                continue
            ink = _ink_rank246(card,suit)
            if ink is None:
                return
            scores = rank_distances(ink,"rank")
            if (len(scores)<2 or scores[0][1]+suit!=value or scores[0][0]>.20
                    or scores[1][0]-scores[0][0]<.05):
                return
        fields["board.verified246"] = make(tuple(cards),.90,(BOARD_X[0]-2,top-3,BOARD_X[len(cards)-1]+48,top+71),
                                          "independent_rank_suit246")


def rank_distances(glyph, prefix):
    prefixes = (prefix,) if isinstance(prefix,str) else tuple(prefix)
    return batch_rank(glyph, templates, prefixes)


def column_glyphs(mask, *, height_range, width_range, area_range):
    columns = np.flatnonzero(np.diff(np.r_[False, mask.any(axis=0), False]))
    found = []
    for left, right in columns.reshape(-1, 2):
        band = mask[:, left:right]
        x, y, w, h = cv2.boundingRect(band)
        if (height_range[0] <= h <= height_range[1] and width_range[0] <= w <= width_range[1]
                and area_range[0] <= np.count_nonzero(band) <= area_range[1]
                and y > 0 and y+h < mask.shape[0]):
            found.append((int(left)+x, y, band[y:y+h, x:x+w]))
    return found


def gold_digits(region):
    hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
    raw = cv2.inRange(hsv, (10, 20, 145), (48, 255, 255))
    clean = np.zeros_like(raw)
    for x, y, glyph in column_glyphs(raw, height_range=(8, 14), width_range=(2, 10), area_range=(11, 80)):
        h, w = glyph.shape
        clean[y:y+h, x:x+w] = glyph
    return clean


def gold_glyphs(mask):
    return [glyph for _, _, glyph in column_glyphs(
        mask, height_range=(8, 14), width_range=(2, 10), area_range=(11, 80))]


def white_glyphs(region):
    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    mask = cv2.inRange(gray, 162, 255)
    return [glyph for _, _, glyph in column_glyphs(
        mask, height_range=(8, 15), width_range=(2, 10), area_range=(10, 90))]


def white_number(region):
    return CACHE.read("pot_white", (region,), (white_glyphs, rank_distances, templates),
                      lambda: _white_number(region))


def _white_number(region):
    result = []
    for glyph in white_glyphs(region):
        ranked = rank_distances(glyph_image(glyph), "white")
        if len(ranked) < 2 or ranked[0][0] > .18 or ranked[1][0]-ranked[0][0] < .05:
            return None
        result.append(ranked[0][1])
    return int("".join(result)) if result else None


def white_number_supports(region, number):
    """Check every digit without turning a close glyph match into an OCR result."""
    glyphs = white_glyphs(region)
    digits = str(number)
    if len(glyphs) != len(digits):
        return False
    for glyph, digit in zip(glyphs, digits):
        scores = rank_distances(glyph_image(glyph), "white")
        if not scores or not any(label == digit and distance <= .22 and distance-scores[0][0] <= .05
                                 for distance, label in scores):
            return False
    return True


def glyph_image(glyph):
    return cv2.resize(glyph, (16, 24), interpolation=cv2.INTER_LINEAR).astype(np.float32)


def wager_glyph_scores(glyph):
    # Callers expect a fresh, mutable list.
    scores = CACHE.read("wager", (glyph,), (glyph_image, templates, digit_templates),
                        lambda: _wager_glyph_scores(glyph))
    return list(scores)


def _wager_glyph_scores(glyph):
    return tuple(batch_rank(glyph_image(glyph), templates, ("digit",), digit_templates))


def match_digits(mask):
    digits = []
    for glyph in gold_glyphs(mask):
        ranked = wager_glyph_scores(glyph)
        if ranked[0][0] > .21 or ranked[1][0]-ranked[0][0] < .045:
            return None
        digits.append(ranked[0][1])
    return int("".join(digits)) if digits else None


def ambiguous_wagers(mask):
    digits = []
    for glyph in gold_glyphs(mask):
        best, alternate, *_ = wager_glyph_scores(glyph)
        if best[0] > .21:
            return set()
        digits.append([digit for score, digit in (best, alternate)
                       if score <= .21 and score-best[0] < .045])
    if not 1 <= len(digits) <= 6 or sum(len(row) > 1 for row in digits) != 1:
        return set()
    return {int("".join(text)) for text in product(*digits) if text[0] != "0"}


def reconcile_wagers(total, base, candidates):
    if total is None or base is None or base > total or any(not row for row in candidates):
        return None
    matching = (wagers for wagers in product(*candidates) if base+sum(wagers) == total)
    first = next(matching, None)
    return first if first is not None and next(matching, None) is None else None


def ocr_wagers(masks):
    stride = 88
    canvas = np.full((len(masks)*stride, 320), 255, dtype=np.uint8)
    for index, mask in enumerate(masks):
        x, y, w, h = cv2.boundingRect(mask)
        if w and h:
            patch = cv2.resize(255-mask[y:y+h, x:x+w], None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
            top = index*stride+10
            canvas[top:top+patch.shape[0], 12:12+patch.shape[1]] = patch
    data = pytesseract.image_to_data(canvas, config="--psm 6 -c tessedit_char_whitelist=0123456789",
                                     output_type=pytesseract.Output.DICT, timeout=2)
    results = [set() for _ in masks]
    for top, text, conf in zip(data["top"], data["text"], data["conf"]):
        if 0 <= top < len(canvas) and text.isascii() and text.isdigit() and float(conf) >= 70:
            index = top//stride
            if masks[index].any() and len(text) == len(gold_glyphs(masks[index])):
                results[index].add(int(text))
    return [next(iter(row)) if len(row) == 1 else None for row in results]


def _pot_numbers(frame, total_rect, base_rect, geometry, encoded):
    # read_fields runs the two lines through OCR together. A change to either
    # crop invalidates both reads. Never reuse the subsequent reconciliation.
    specs = ((total_rect, "pot-total"), (base_rect, "pot-base"))
    context = (geometry, encoded, specs, read_fields, table_reader.digit_mask,
               table_reader.read_template_number, table_reader.read_single,
               pytesseract.pytesseract.tesseract_cmd, os.environ.get("TESSDATA_PREFIX"),
               os.environ.get("PATH"), pytesseract.image_to_data, pytesseract.image_to_string)
    return CACHE.read("pot", tuple(crop(frame, rect) for rect, _ in specs), context,
                      lambda: tuple(read_fields(frame, list(specs))))


def money(frame, make, fields, ocr_available, geometry, *, alternate_total_reader=None, encoded=False):
    wagers = COMPACT_WAGERS if geometry == "compact" else WAGERS
    total_rect, base_rect = (COMPACT_TOTAL, COMPACT_BASE) if geometry == "compact" else (TOTAL, BASE)
    masks = [gold_digits(crop(frame, rect)) for rect in wagers]
    guesses = [match_digits(mask) if mask.any() else 0 for mask in masks]
    candidates = [set() if value is None else {value} for value in guesses]
    direct_encoded = {}
    if encoded and geometry:
        from .replay_evidence import compressed_wager_mask, stake_options235

        for index, rect in enumerate(wagers):
            region = crop(frame, rect)
            mask = compressed_wager_mask(region)
            if geometry == "compact":
                supported = stake_options235(region, mask, masks[index])
                if supported:
                    candidates[index] = supported
                    if mask.any():
                        masks[index] = mask
                    guesses[index] = next(iter(supported)) if len(supported) == 1 else None
                    direct_encoded[index] = guesses[index]
                    continue
            if guesses[index] not in (None, 0):
                continue
            value = match_digits(mask) if mask.any() else None
            if value is not None and value > 0:
                candidates[index].add(value)
                direct_encoded[index] = value
    total = base = None
    verified = None
    conflicting_total = None
    try:
        if ocr_available and geometry is not None:
            pair = compact_pair(frame, total_rect, base_rect, candidates) if geometry=="compact" else None
            total, base = pair or _pot_numbers(frame, total_rect, base_rect, geometry, encoded)
            if geometry == "compact":
                template_total = white_number(crop(frame, total_rect))
                if template_total is not None:
                    total = template_total
                template_base = white_number(crop(frame, base_rect))
                if template_base is not None:
                    base = template_base
            elif base is None and total is not None:
                base = white_number(crop(frame, base_rect))
            if (geometry == "full" and base is not None and total is not None and base != total
                    and not any(mask.any() for mask in masks)):
                # Both displays refer to the same amount while all wager regions are clear.
                # Require the independently read collected value to fit the total's visible glyphs.
                conflicting_total = total
                total = base if white_number_supports(crop(frame, total_rect), base) else None
            verified = reconcile_wagers(total, base, candidates)
            if (verified is None and alternate_total_reader is not None
                    and base is not None and all(value is not None for value in guesses)):
                total_region = crop(frame, total_rect)
                expected = base+sum(guesses)
                if (alternate_total_reader(total_region) == expected
                        and white_number_supports(total_region, expected)):
                    conflicting_total = total
                    total = expected
                    verified = reconcile_wagers(total, base, candidates)
            if verified is None and total is not None and base is not None and any(mask.any() for mask in masks):
                for row, value in zip(candidates, ocr_wagers(masks)):
                    if value is not None:
                        row.add(value)
                verified = reconcile_wagers(total, base, candidates)
                if verified is None and sum(not row for row in candidates) <= 3:
                    narrowed = [row | ambiguous_wagers(mask) for row, mask in zip(candidates, masks)]
                    verified = reconcile_wagers(total, base, narrowed)
    except (RuntimeError, pytesseract.TesseractError):
        pass
    if conflicting_total is not None:
        fields["pot.total_candidate"] = make(conflicting_total, .55, total_rect, "unresolved_original_ocr")
    for key, value, rect in (("pot.total", total, total_rect), ("pot.collected", base, base_rect)):
        reason = ("seat_amounts_reconciled" if verified is not None else
                  "visible_numeric_display" if value is not None else "numeric_display_unconfirmed")
        if key == "pot.total" and conflicting_total is not None:
            reason = ("visible_pot_glyphs_and_wagers_agree" if value is not None
                      else "pot_displays_conflict")
        fields[key] = make(value, .90 if verified is not None else .79 if value is not None else 0,
                           rect, reason)
    for seat, rect in enumerate(wagers, 1):
        value = verified[seat-1] if verified is not None else None
        row = candidates[seat-1]
        observed = next(iter(row)) if masks[seat-1].any() and len(row) == 1 else None
        fields[f"seat.{seat}.bet_candidate"] = make(observed, .79 if observed is not None else 0, rect,
            "unreconciled_visible_digits" if observed is not None else "no_unambiguous_visible_digits")
        fields[f"seat.{seat}.bet"] = make(value, .90 if value is not None else 0, rect,
            "encoded_wager_digits_reconciled" if value is not None and direct_encoded.get(seat-1) == value
            else "seat_amounts_reconciled" if value is not None else
            "seat_not_displayed" if fields[f"seat.{seat}.occupied"].value is False else "seat_amount_unreconciled")


def counter_glyph(frame):
    region = crop(frame, COUNTER)
    hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
    pink = cv2.inRange(hsv, (150, 95, 117), (178, 255, 255))
    _, _, stats, _ = cv2.connectedComponentsWithStats(pink)
    candidates = [(x, y, w, h) for x, y, w, h, area in stats[1:]
                  if 12 <= w <= 19 and 12 <= h <= 19 and area >= 100]
    if len(candidates) != 1:
        return None
    x, y, w, h = candidates[0]
    inner = hsv[y+2:y+h-2, x+3:x+w-3]
    ink = cv2.inRange(inner, (0, 0, 160), (179, 150, 255))
    x, y, w, h = cv2.boundingRect(ink)
    return ink[y:y+h, x:x+w] if 2 <= w <= 9 and 5 <= h <= 11 else None


COMPACT_BOTTOM_HEAD = (298, 672, 310, 684)


def compact_bottom_squid_pixels(frame):
    region = cv2.cvtColor(crop(frame, COMPACT_BOTTOM_HEAD), cv2.COLOR_BGR2HSV)
    return cv2.countNonZero(squid_color(region))


_COUNTER_DIGITS = np.array([[int(v,16) for v in row] for row in (
    # Green-channel contrast, 7 x 9 on the normalized 556 x 984 canvas.
    # Reviewed examples 1-7 from 20261208_012240, 8 from 20261204_015418
    # frame 1090. No seat data.
    '0001210007dd40006ae400016e400005d400005d400005c4001026200100000',
    '002442000beed202c66e301326e20004c91004c91000ef87200aa9830000000',
    '001342001bedc101a57e30036be20028ff201624d401dbad200488500000000',
    '00002300003dd10018ff1006cbe100ea9e104ffff701449e200104700000100',
    '0014441006fec200ad64000cfeb100567e500632b700acae300279700000000',
    '0002321003cd6000cf94000ffec201f84c501f62b600bdae300379610011001',
    '013444102bcdf401227e311019a00004d600019c20003d60000362000000000',
    '002442000beec100fa8e300cfef100ecae202f52c401ec9e200489500000000',
)], dtype=np.float32)
_COUNTER_DIGITS /= np.linalg.norm(_COUNTER_DIGITS, axis=1, keepdims=True)


def counter_reading(frame):
    # H.264 chroma subsampling erases the white core of the tiny number.
    # Require both the pink disc and the separate salmon head and tentacles.
    icon = crop(frame, COUNTER_ICON)
    salmon = cv2.inRange(icon, (60, 65, 165), (234, 230, 255))
    hsv = cv2.cvtColor(crop(frame, COUNTER), cv2.COLOR_BGR2HSV)
    pink = cv2.inRange(hsv, (150, 95, 117), (178, 255, 255))
    if (cv2.countNonZero(pink[6:22, 5:20]) >= 135
            and cv2.countNonZero(salmon[12:19, 10:18]) >= 34
            and cv2.countNonZero(salmon[25:37, 1:24]) >= 35):
        digit = frame[75:84, 78:85, 1].astype(np.float32)
        bg = np.median(digit[:,0])
        ink = np.clip(digit-bg, 0, 120).ravel()
        norm = np.linalg.norm(ink)
        if 170 <= norm <= 640:
            scores = _COUNTER_DIGITS @ (ink/norm)
            second, first = scores.argsort()[-2:]
            if scores[first] >= .978 and scores[first]-scores[second] >= .033:
                return int(first)+1, COUNTER_ICON, 'squid_icon_contrast_digit'
    # A rectangular obstruction must not fall back to the old solid "8".
    if (cv2.countNonZero(salmon[12:23, 13:18]) < 10
            or np.count_nonzero(frame[75:84,78:85,1] > 225) > 40):
        return None, COUNTER_ICON, 'counter_missing_or_ambiguous'
    glyph = counter_glyph(frame)
    scores = rank_distances(glyph_image(glyph), "counter") if glyph is not None else []
    count = (int(scores[0][1]) if len(scores) >= 2 and scores[0][0] <= .19
             and scores[1][0]-scores[0][0] >= .047 else None)
    return count, COUNTER, "pink_counter_digit" if count is not None else "counter_missing_or_ambiguous"


def squid(frame, make, fields, geometry, *, compact_bottom_avatar=False):
    count, rect, reason = counter_reading(frame)
    fields["squid.remaining"] = make(count, .86 if count is not None else 0, rect, reason)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    corners = COMPACT_BADGES if geometry == "compact" else BADGES
    for seat, (x, y) in enumerate(corners, 1):
        dx, dy = SQUID_HEAD_OFFSETS.get(geometry, SQUID_HEAD_OFFSETS["full"])[seat-1]
        rect = (x+dx, y+dy, x+dx+9, y+dy+8)
        head = squid_color(crop(hsv, rect))
        pink = cv2.countNonZero(head)
        compact_bottom = seat == 1 and compact_bottom_avatar
        if compact_bottom:
            rect = COMPACT_BOTTOM_HEAD
            pink = compact_bottom_squid_pixels(frame)
        occupied = fields[f"seat.{seat}.occupied"].value is True or (seat == 1 and compact_bottom_avatar)
        if geometry and pink >= (55 if compact_bottom else 40):
            value, confidence, reason = "present", .88, "exposed_squid_head"
        elif geometry and occupied and pink <= 10:
            value, confidence, reason = "absent", .86, "clear_exposed_squid_area"
        else:
            value, confidence, reason = None, 0, "exposed_squid_area_unconfirmed"
        fields[f"squid.seat.{seat}"] = make(value, confidence, rect, reason)
