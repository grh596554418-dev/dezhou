"""Additional replay evidence for actions, rooms and chip receipts."""

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .h5_831 import (COMPACT_BASE, COMPACT_TOTAL, COMPACT_WAGERS, WAGERS, column_glyphs,
                     glyph_image, gold_digits, gold_glyphs, reconcile_wagers)
from .roi85 import CACHE
from .fast89 import rank as batch_rank
from .vision import score_template
from table_reader import BASE, STACKS, TOTAL, crop, digit_glyphs, digit_mask, digit_templates

ROOM = {"full": (259, 499, 304, 514), "compact": (258, 475, 304, 492)}


@lru_cache(maxsize=1)
def receipt_templates():
    with np.load(Path(__file__).with_name("replay_receipts.npz"), allow_pickle=False) as data:
        return dict(data.items())


@lru_cache(maxsize=1)
def cue_templates():
    with np.load(Path(__file__).with_name("replay_cues.npz"), allow_pickle=False) as data:
        return dict(data.items())


def gray_crop(frame, rect):
    return cv2.cvtColor(crop(frame, rect), cv2.COLOR_BGR2GRAY)


def detail(gray):
    return cv2.subtract(gray, cv2.GaussianBlur(gray, (5, 5), 0))


COMPACT_STACKS = ((244, 836, 311, 859), (410, 572, 476, 596), (410, 419, 476, 443),
                  (410, 272, 476, 296), (295, 190, 359, 212), (195, 190, 260, 212),
                  (75, 272, 146, 296), (75, 419, 146, 443), (75, 572, 146, 596))

def receipt_rank_distances(glyph, prefix, extra=None):
    return batch_rank(glyph, receipt_templates, (prefix, extra) if extra else (prefix,))


def number_from_glyphs(glyphs, prefix, extra=None):
    result = []
    for glyph in glyphs:
        ranked = receipt_rank_distances(glyph_image(glyph), prefix, extra)
        if len(ranked) < 2 or ranked[0][0] > .18 or ranked[1][0]-ranked[0][0] < .05:
            return None
        result.append(ranked[0][1])
    return int("".join(result)) if result else None


def white_number(region, prefix="white", extra=None):
    context = (prefix, extra, number_from_glyphs, white_glyphs, receipt_rank_distances, receipt_templates)
    return CACHE.read("receipt", (region,), context,
                      lambda: number_from_glyphs(white_glyphs(region), prefix, extra))


def room_glyphs(frame, geometry):
    x, y, _, bottom = ROOM[geometry]
    # Exclude both flanking icons. All six digit runs must fit the room caption.
    left = x if geometry == "compact" else x-2
    gray = gray_crop(frame, (left, y, x+41, bottom))
    background = cv2.morphologyEx(gray, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    ink = cv2.inRange(cv2.subtract(gray, background), 17, 255)
    parts = column_glyphs(ink, height_range=(7, 10), width_range=(2, 7), area_range=(9, 60))
    if len(parts) != 6 or sum(np.count_nonzero(g) for _, _, g in parts) != np.count_nonzero(ink):
        return []
    if any(not 5 <= b[0]-a[0] <= 8 or abs(b[1]-a[1]) > 1 for a, b in zip(parts, parts[1:])):
        return []
    return [glyph_image(g) for _, _, g in parts]


def read_room_glyphs(frame, geometry):
    x, y, _, bottom = ROOM[geometry]
    bank = receipt_templates()
    lock = detail(gray_crop(frame, (x-17, y, x-2, bottom)))
    if score_template(lock, bank[f"lock_{geometry}"]) < .84:
        return None
    digits = []
    for glyph in room_glyphs(frame, geometry):
        scores = {}
        for key, sample in bank.items():
            if key.startswith("roomdigit_"):
                digit = key.split("_")[1]
                distance = float(np.abs(glyph-sample).mean())/255
                scores[digit] = min(scores.get(digit, 1), distance)
        ranked = sorted((distance, digit) for digit, distance in scores.items())
        if ranked[0][0] > .09 or ranked[1][0]-ranked[0][0] < .05:
            return None
        digits.append(ranked[0][1])
    return "".join(digits) if len(digits) == 6 else None


# Seat order follows the project. Each point is (x, badge y, avatar y) on the reference canvas.
ACTION_CENTERS = {
    "compact": ((278, 662, 704), (442, 503, 542), (442, 350, 389), (442, 204, 242),
                (325, 121, 160), (230, 121, 160), (113, 204, 242), (113, 350, 389), (113, 503, 542)),
    "full": ((278, 696, 736), (451, 527, 568), (451, 367, 407), (451, 213, 252),
             (327, 126, 166), (228, 126, 166), (105, 213, 252), (105, 367, 407), (105, 527, 568)),
}
ACTION_ASSETS = Path(__file__).with_name("replay_action_text.npz")


def net_glyphs(frame, x, y):
    """A positive net result is yellow, centered above the name, and starts with a plus."""
    region = frame[y-29:y-8, x-36:x+36].astype(np.int16)
    b, g, r = cv2.split(region)
    mask = ((r > 140) & (g > b + 15) & (r > b + 25)).astype(np.uint8)*255
    glyphs = column_glyphs(mask, height_range=(4, 16), width_range=(2, 12), area_range=(7, 160))
    if len(glyphs) < 2 or sum(np.count_nonzero(v) for _, _, v in glyphs) != np.count_nonzero(mask):
        return []
    return [v for _, _, v in glyphs]


def winner_nets(frame, geometry):
    result = []
    for x, y, _ in ACTION_CENTERS[geometry]:
        value = None
        glyphs = net_glyphs(frame, x, y)
        if glyphs:
            plus = glyph_image(glyphs[0])
            delta = min(float(np.abs(plus-sample).mean())/255 for key, sample in receipt_templates().items()
                        if key.startswith("netplus_"))
            if delta <= .13:
                value = number_from_glyphs(glyphs[1:], "net")
        if value is None and geometry == "compact":
            from .net160 import compact_net
            value = compact_net(frame, x, y)
        result.append(value)
    return tuple(result)


def transfer_glyphs(frame, x, y):
    region = frame[y-29:y-8, x-36:x+36, 2]
    mask = (region > 140).astype(np.uint8)*255
    parts = column_glyphs(mask, height_range=(1, 16), width_range=(2, 12), area_range=(3, 150))
    if len(parts) < 2 or sum(np.count_nonzero(g) for _, _, g in parts) != np.count_nonzero(mask):
        return []
    return [g for _, _, g in parts]


def table_transfers(frame):
    amounts = []
    for x, y, _ in ACTION_CENTERS["full"]:
        parts = transfer_glyphs(frame, x, y)
        if not parts:
            return None
        sign = parts[0]
        value = number_from_glyphs(parts[1:], "transfer")
        if value is None or value <= 0:
            return None
        if 1 <= sign.shape[0] <= 3 and 4 <= sign.shape[1] <= 9:
            amounts.append(-value)
        elif min(float(np.abs(glyph_image(sign)-sample).mean())/255 for key, sample in receipt_templates().items()
                 if key.startswith("netplus_")) <= .15:
            amounts.append(value)
        else:
            return None
    return tuple(amounts) if sum(amounts) == 0 and min(amounts) < 0 else None


@lru_cache(maxsize=2)
def action_templates(geometry):
    with np.load(ACTION_ASSETS, allow_pickle=False) as data:
        return {key: cv2.resize(img, (30, 14)) if geometry == "full" else img
                for key, img in data.items() if key in ("fold", "check", "bet", "raise", "call")}


@lru_cache(maxsize=1)
def muck_template():
    with np.load(ACTION_ASSETS, allow_pickle=False) as data:
        return data["full_muck"]


def showdown_seats(frame, labels):
    """Locate two exposed card faces or the distinct showdown muck text at a live seat."""
    result = []
    for label, (x, _, y) in zip(labels, ACTION_CENTERS["full"]):
        result.append(None)
        if label == "fold":
            continue
        face = frame[y-33:y+34, x-41:x+42]
        center = cv2.cvtColor(face[19:48, 19:64], cv2.COLOR_BGR2GRAY)
        if score_template(center, muck_template()) >= .84:
            result[-1] = "muck"
            continue
        light = (np.min(face, axis=2) > 175).astype(np.uint8)
        _, _, stats, _ = cv2.connectedComponentsWithStats(light)
        cards = sorted((int(left), int(top)) for left, top, w, h, area in stats[1:]
                       if 26 <= w <= 40 and 47 <= h <= 61 and area >= 750
                       and (light[top+6:top+24, left+3:left+w-3] == 0).sum() >= 12
                       and (light[top+27:top+h-4, left+3:left+w-3] == 0).sum() >= 22)
        if (len(cards) == 2 and 32 <= cards[1][0]-cards[0][0] <= 44
                and abs(cards[1][1]-cards[0][1]) <= 5):
            result[-1] = "two_faces"
    return tuple(result)



@lru_cache(maxsize=1)
def auto_play_template():
    with np.load(ACTION_ASSETS,allow_pickle=False) as data:
        return data["auto_play"]


def auto_play_seats(frame, geometry):
    values=[]
    for x,_,y in ACTION_CENTERS[geometry]:
        region=frame[y-17:y+18,x-27:x+28]
        b,g,r=cv2.split(region.astype(np.int16))
        banner=(r>=140)&(g>=105)&(r-g>=12)&(g-b>=22)
        values.append(bool(banner.sum()>=400 and score_template(
            cv2.cvtColor(region,cv2.COLOR_BGR2GRAY),auto_play_template())>=.80))
    return tuple(values)

def _action_label(frame, gray, templates, center):
    x, badge_y, face_y = center
    face = gray[face_y-11:face_y+12, x-19:x+20]
    if score_template(face, templates["fold"]) >= .68:
        return "fold"
    ends = frame[badge_y-2:badge_y+3, [x-20, x+20]].mean(axis=(0, 1))
    blue, green, red = ends
    ribbon = (red > green+40 and green > blue+35 or blue > green+35 and green > red+35
              or green > red+70 and green > blue+18)
    label = None
    if ribbon:
        text = gray[badge_y-10:badge_y+11, x-19:x+20]
        scores = sorted((score_template(text, glyph), kind) for kind, glyph in templates.items()
                        if kind != "fold")
        if scores[-1][0] >= .69 and scores[-1][0]-scores[-2][0] >= .06:
            label = scores[-1][1]
    return label


def action_labels(frame, geometry, *, regions=None):
    """Only the avatar fold text and the colored name ribbon can signal an action."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    templates = action_templates(geometry)
    labels = []
    for seat, center in enumerate(ACTION_CENTERS[geometry], 1):
        args = (frame, gray, templates, center)
        labels.append(_action_label(*args) if regions is None else
                      regions.read(f"seat.{seat}.action", _action_label, *args))
    return tuple(labels)




@lru_cache(maxsize=1)
def undealt_templates():
    with np.load(ACTION_ASSETS,allow_pickle=False) as data:
        return tuple(data[key] for key in data.files if key.startswith("undealt_"))


def undealt_overlays(frame, geometry):
    for x,_,y in ACTION_CENTERS[geometry]:
        region=cv2.cvtColor(frame[y-29:y+4,x-30:x+31],cv2.COLOR_BGR2GRAY)
        yield max(score_template(region,sample) for sample in undealt_templates())>=.83

def supplemental_stack_candidates(frame, geometry):
    """Read only the compact stack bubble using manually confirmed digits."""
    if geometry!="compact":
        return ()
    return tuple(white_number(crop(frame,rect),"compactstack","confirmedstack")
                 for rect in COMPACT_STACKS)

def stack_candidates(frame, geometry):
    if geometry == "compact":
        for rect in COMPACT_STACKS:
            yield white_number(crop(frame, rect), "stack", "compactstack")
    else:
        for rect in STACKS:
            glyphs = digit_glyphs(digit_mask(crop(frame, rect), "stack-browser"))
            yield number_from_glyphs(glyphs, "stack", "fullstack")


def compressed_wager_mask(region, *, threshold=140):
    # Chroma subsampling can remove the yellow interior of a thin digit.
    # Segment its luma-like red outline first, then reject blue chips and white text.
    red = cv2.inRange(region[:, :, 2], threshold, 255)
    mask = np.zeros_like(red)
    for x, y, glyph in column_glyphs(red, height_range=(8, 14), width_range=(2, 10), area_range=(11, 80)):
        h, w = glyph.shape
        pixels = region[y:y+h, x:x+w][glyph != 0].astype(np.int16)
        if np.median(pixels[:, 2] - pixels[:, 0]) > 0:
            mask[y:y+h, x:x+w] = glyph
    return mask


def white_glyphs(region, threshold=162):
    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    mask = cv2.inRange(gray, threshold, 255)
    return [glyph for _, _, glyph in column_glyphs(
        mask, height_range=(8, 15), width_range=(2, 10), area_range=(10, 90))]


def match_digits(mask, full=False, compact=False):
    digits = []
    for glyph in gold_glyphs(mask):
        prefixes = ("digit",) + (("fullbet",) if full else ()) + (("compactbet",) if compact else ())
        ranked = batch_rank(glyph_image(glyph), receipt_templates, prefixes, digit_templates)
        if ranked[0][0] > .21 or ranked[1][0]-ranked[0][0] < .045:
            return None
        digits.append(ranked[0][1])
    return int("".join(digits)) if digits else None


def compact_wager_options(mask):
    from itertools import product
    from .h5_831 import wager_glyph_scores

    options = []
    for glyph in gold_glyphs(mask):
        scores = wager_glyph_scores(glyph)
        options.append([digit for distance, digit in scores[:2]
                        if distance <= .25 and distance-scores[0][0] < .045])
    if not 1 <= len(options) <= 6 or sum(len(row)>1 for row in options)>1:
        return set()
    return {int("".join(row)) for row in product(*options) if row[0] != "0"}


def ordinary_wager_options(region, mask):
    """Read compressed yellow stakes before treating missing gold ink as zero.

    Two red cutoffs must preserve the full digit count and amount. Softer
    strokes may supply alternatives only when repeated in both soft masks.
    The caller still requires a unique whole-table balance.
    """
    if not mask.any():
        return set()
    count = len(gold_glyphs(mask))
    if not 1 <= count <= 3:
        return set()
    def options(threshold):
        m = mask if threshold == 140 else compressed_wager_mask(region, threshold=threshold)
        if len(gold_glyphs(m)) != count:
            return set()
        return {x for x in compact_wager_options(m) if x > 0 and len(str(x)) == count}
    primary = options(140)
    repeated = primary & options(160)
    if len(repeated) == 1 and count < 3:
        return repeated
    soft = options(128) & options(132)
    return repeated | soft


def stake_options235(region, mask, gold):
    """High-contrast retry for merged strokes and long all-in amounts.

    Never copy a neighbour's amount. Retain every locally supported
    alternative until the table-wide balance has exactly one solution.
    """
    ordinary = ordinary_wager_options(region, mask)
    if not mask.any() and not gold.any():
        return set()
    if ordinary and len(compact_wager_options(mask)) == 1:
        return ordinary
    count = len(gold_glyphs(mask))
    common = None
    for threshold in (152, 156, 164):
        strong = compressed_wager_mask(region, threshold=threshold)
        length = len(gold_glyphs(strong))
        if not 2 <= length <= 5 or count and length != count:
            return ordinary
        options = {n for n in compact_wager_options(strong) if len(str(n)) == length}
        common = options if common is None else common & options
        if not common:
            return ordinary
    return ordinary | common


def _wager_candidates(region, compact):
    ordinary = gold_digits(region)
    mask = compressed_wager_mask(region)
    candidates = {0} if not ordinary.any() else {match_digits(ordinary)} - {None}
    if compact:
        supported = stake_options235(region, mask, ordinary)
        if supported:
            return frozenset(supported)
    if mask.any():
        value = match_digits(mask)
        if value is None:
            value = match_digits(mask, full=not compact, compact=compact)
        if value is None and not compact:
            value = number_from_glyphs(gold_glyphs(mask), "fullbet")
        if value is not None:
            candidates.add(value)
    return frozenset(candidates)


def recover_encoded_money(frame, geometry, *, regions=None):
    """Accept alternate segmentation only when every seat has a unique balanced assignment."""
    compact = geometry == "compact"
    rectangles = COMPACT_WAGERS if compact else WAGERS
    total_rect, base_rect = (COMPACT_TOTAL, COMPACT_BASE) if compact else (TOTAL, BASE)
    choices = []
    for seat, rect in enumerate(rectangles, 1):
        region = crop(frame, rect)
        choices.append(_wager_candidates(region, compact) if regions is None else
                       regions.read(f"seat.{seat}.bet", _wager_candidates, region, compact))
    total_region, base_region = crop(frame, total_rect), crop(frame, base_rect)
    base = white_number(base_region)
    if base is None and not compact:
        base = white_number(base_region, extra="fullwhite")
    total = white_number(total_region)
    if total is None and not compact:
        total = white_number(total_region, extra="fullwhite")
    totals = {total} if total is not None else (
        {number_from_glyphs(white_glyphs(total_region, threshold), "white", "fullwhite")
         for threshold in (150, 190)} if not compact else set())
    matches = [(value, base, amounts) for value in totals
               if (amounts := reconcile_wagers(value, base, choices)) is not None]
    if compact and not matches:
        from .h5_stacks import plate_value

        x, y, right, bottom = total_rect
        total_reads = {plate_value(crop(frame, (x+inset, y-3, right-inset, bottom+3)))
                       for inset in (15, 19)} - {None}
        if len(total_reads) == 1:
            total = total_reads.pop()
            collected = plate_value(base_region)
            amounts = reconcile_wagers(total, collected, choices)
            if amounts is None:
                if collected is None:
                    x0, y0, x1, y1 = base_rect
                    shifted = [plate_value(crop(frame, (x0+dx, y0-3, x1+dx, y1-3)))
                               for dx in (-5, 0, 5)]
                    collected = shifted[0] if len(set(shifted)) == 1 else base
                refined = []
                for rect, existing in zip(rectangles, choices):
                    mask = compressed_wager_mask(crop(frame, rect))
                    options = compact_wager_options(mask) if mask.any() else set()
                    refined.append(existing | options)
                amounts = reconcile_wagers(total, collected, refined)
            if amounts is not None:
                matches.append((total, collected, amounts))
    return matches[0] if len(matches) == 1 else None


def room_number(frame, geometry, cues):
    current = detail(gray_crop(frame, ROOM[geometry]))
    matches = {}
    prefix = f"room_{geometry}_"
    for name, sample in cues.items():
        if not name.startswith(prefix):
            continue
        full = score_template(current, sample)
        edges = (0, 6, 13, 20, 26, 33, 40) if geometry == "full" else (1, 8, 15, 21, 27, 34, 42)
        digits = [score_template(current[:, a:b], sample[:, a:b]) for a, b in zip(edges, edges[1:])]
        if full >= .84 and min(digits) >= .84:
            room = name[len(prefix):].split("_", 1)[0]
            matches[room] = max(full, matches.get(room, 0.))
    if len(matches) == 1:
        return next(iter(matches.items()))
    room = read_room_glyphs(frame, geometry) if not matches else None
    return (room, .90) if room else (None, 0.)


