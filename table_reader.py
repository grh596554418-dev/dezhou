"""Read the fixed 556×984 WePoker H5 table layout."""

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pytesseract


# Seat order: bottom, then around the screen via the right side.
STACKS = ((248, 778, 310, 795), (423, 606, 485, 622), (423, 442, 485, 459),
          (423, 285, 485, 302), (300, 197, 358, 214), (198, 197, 258, 214),
          (73, 285, 131, 302), (73, 442, 131, 459), (73, 606, 131, 622))
BETS = ((334, 714, 369, 732), (352, 561, 403, 578), (352, 398, 403, 415),
        (352, 240, 403, 257), (323, 219, 377, 236), (217, 219, 270, 236),
        (154, 240, 202, 257), (154, 398, 202, 415), (154, 561, 202, 578))
SQUIDS = ((290, 706), (468, 535), (469, 372), (468, 217), (340, 126),
          (193, 126), (66, 217), (66, 372), (66, 535))
ROOT = Path(__file__).resolve().parent
TOTAL = (244, 256, 313, 277)
BASE = (263, 286, 312, 307)
CALL = (348, 727, 409, 751)
STACKS_WITH_BROWSER = ((248, 857, 310, 876), (420, 585, 481, 604), (420, 426, 481, 445),
                       (420, 274, 481, 293), (296, 190, 359, 209), (196, 190, 260, 209),
                       (74, 274, 140, 293), (74, 426, 140, 445), (74, 585, 140, 604))
BETS_WITH_BROWSER = ((334, 689, 369, 709), (369, 542, 406, 561), (369, 384, 408, 403),
                     (368, 232, 403, 250), (324, 212, 365, 230), (227, 212, 267, 230),
                     (151, 232, 204, 250), (155, 384, 203, 403), (154, 542, 195, 561))
WAGER_BETS_COMPACT = ((334, 689, 369, 709), (354, 542, 403, 561), (354, 384, 403, 403),
                      (354, 232, 403, 250), (322, 212, 369, 230), (221, 212, 267, 230),
                      (157, 232, 204, 250), (157, 384, 203, 403), (157, 542, 201, 561))


def browser_chrome(frame):
    return frame[944:955, 45:510].mean() > 174


def crop(frame, rect):
    x0, y0, x1, y1 = rect
    return frame[y0:y1, x0:x1]


def digit_mask(region, color):
    if color == "covered":
        return np.zeros(region.shape[:2], dtype=np.uint8)
    if color == "bet":
        ink = cv2.inRange(region[:, :, 2], 130, 255)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
        for label, (x, _, _, height, area) in enumerate(stats[1:], 1):
            if height < 7 or area < 8 or x == 0 and height > 12:
                ink[labels == label] = 0
        return ink
    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    if gray.max() - int(np.median(gray)) < 21:
        return np.zeros_like(gray)
    if color.startswith("pot-") and gray.max() < 175:
        return np.zeros_like(gray)
    if color == "stack-browser" or color.startswith("pot-"):
        midpoint = int((int(gray.max())+np.median(gray))/2)
        return cv2.inRange(gray, midpoint, 255)
    return cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]


def digit_glyphs(mask):
    clean = np.zeros_like(mask)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    components = []
    for label, (_, _, _, height, area) in enumerate(stats[1:], 1):
        if height >= 7 and area >= 9:
            clean[labels == label] = 255
            x, y, w, h, _ = stats[label]
            components.append((x, (labels[y:y+h, x:x+w] == label).astype(np.uint8)*255))
    if all(glyph.shape[1] <= .95*glyph.shape[0] for _, glyph in components):
        return [glyph for _, glyph in sorted(components, key=lambda item: item[0])]
    columns = np.flatnonzero(np.diff(np.r_[False, clean.any(axis=0), False]))
    glyphs = []
    for left, right in columns.reshape(-1, 2):
        x, y, w, h = cv2.boundingRect(clean[:, left:right])
        glyphs.append(clean[y:y+h, left+x:left+x+w])
    return glyphs


@lru_cache(maxsize=1)
def digit_templates():
    templates = []
    with np.load(ROOT / "assistant_digit_templates.npz") as samples:
        for key in samples.files:
            color, digit, _ = key.split("_")
            glyph = samples[key]
            templates.append((color, digit, glyph.shape[1] / glyph.shape[0],
                              cv2.resize(glyph, (16, 24), interpolation=cv2.INTER_LINEAR).astype(np.float32)))
    return templates


def read_template_number(glyphs, color):
    number = []
    for glyph in glyphs:
        ratio = glyph.shape[1] / glyph.shape[0]
        if ratio > .95:
            return None
        scaled = cv2.resize(glyph, (16, 24), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        scores = {}
        for template_color, digit, template_ratio, template in digit_templates():
            if template_color != color:
                continue
            score = float(np.abs(scaled-template).mean()) / 255 + .5*abs(ratio-template_ratio)
            scores[digit] = min(scores.get(digit, 1), score)
        ranked = sorted((score, digit) for digit, score in scores.items())
        if len(ranked) < 2 or ranked[0][0] > .14 or ranked[1][0] - ranked[0][0] < .04:
            return None
        number.append(ranked[0][1])
    return int("".join(number)) if number else None


def read_fields(frame, fields):
    """Run one OCR pass for all fields, retaining the field-specific confidence."""
    stride, inset = 94, 8
    lines = np.full((stride * len(fields), 315), 255, dtype=np.uint8)
    result = [None]*len(fields)
    pending = {}
    for index, (rect, color) in enumerate(fields):
        mask = digit_mask(crop(frame, rect), color)
        glyphs = digit_glyphs(mask)
        if not glyphs:
            continue
        result[index] = read_template_number(glyphs, color)
        if result[index] is not None:
            continue
        pending[index] = (rect, color, mask, glyphs)
        scaled = cv2.resize(255-mask, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        h, w = scaled.shape
        y = stride*index + inset
        lines[y:y+h, 13:13+w] = scaled
    if not pending:
        return result
    data = pytesseract.image_to_data(
        lines, config="--psm 6 -c tessedit_char_whitelist=0123456789",
        output_type=pytesseract.Output.DICT, timeout=2,
    )
    occupied = set()
    for text, y, conf in zip(data["text"], data["top"], data["conf"]):
        if not text.isascii() or not text.isdigit() or not 0 <= y < lines.shape[0]:
            continue
        index = y // stride
        if index not in pending:
            continue
        if index in occupied:
            result[index] = None
            continue
        occupied.add(index)
        _, _, _, glyphs = pending[index]
        if float(conf) >= 65 and len(text) >= len(glyphs):
            result[index] = int(text)
    for index, (rect, color, mask, glyphs) in pending.items():
        if result[index] is not None and all(g.shape[1] <= .95*g.shape[0] for g in glyphs):
            continue
        if color != "bet":
            gray = cv2.cvtColor(crop(frame, rect), cv2.COLOR_BGR2GRAY)
            midpoint = int((int(gray.max())+np.median(gray))/2)
            mask = cv2.inRange(gray, midpoint, 255)
        x, y, w, h = cv2.boundingRect(mask)
        if not w or not h:
            continue
        ink = cv2.resize(255-mask[y:y+h, x:x+w], None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
        ink = cv2.copyMakeBorder(ink, 16, 16, 16, 16, cv2.BORDER_CONSTANT, value=255)
        candidate = read_single(ink)
        previous = result[index]
        minimum_digits = max(len(glyphs), len(str(previous))+1 if previous is not None else 0)
        if candidate.isascii() and candidate.isdigit() and len(candidate) >= minimum_digits:
            result[index] = int(candidate)
    return result


class SquidReader:
    def __init__(self):
        self.badges = [self.reference(name) for name in ("owner", "owner_left", "owner_top", "owner_shark")]
        self.badges = [squid_color(cv2.cvtColor(badge, cv2.COLOR_BGR2HSV)) for badge in self.badges]
        self.browser_badges = self.badges + [
            squid_color(cv2.cvtColor(self.reference(name), cv2.COLOR_BGR2HSV))
            for name in ("browser_owner_left", "browser_owner_right")
        ]
        self.counters = {int(p.stem): self.reference(p.stem)
                         for p in (ROOT / "assistant_squid_templates").glob("[0-9].png")}
        self.browser_counters = {int(p.stem[-1]): self.reference(p.stem)
                                 for p in (ROOT / "assistant_squid_templates").glob("browser_[0-9].png")}

    @staticmethod
    def reference(name):
        path = ROOT / "assistant_squid_templates" / f"{name}.png"
        return cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)

    def read(self, frame):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        # Table counter is a white digit on a pink circle, independent of seat badges.
        browser = browser_chrome(frame)
        spot = crop(frame, (75, 64, 94, 84) if browser else (79, 66, 97, 84)).astype(np.float32)
        counters = self.browser_counters if browser else self.counters
        scores = sorted((float(np.mean(np.abs(spot - template))), count)
                        for count, template in counters.items())
        remaining = scores[0][1] if scores and scores[0][0] < 16 and (
            len(scores) == 1 or scores[1][0] - scores[0][0] >= 1.5
        ) else None
        owners = []
        offsets = (0, -19, -14, -10, -6, -6, -10, -14, -19) if browser else (0,)*9
        for seat, ((x, y), offset) in enumerate(zip(SQUIDS, offsets)):
            y += offset
            area = hsv[y-7:y+28, x-16:x+37] if browser else hsv[y-7:y+27, x-7:x+29]
            orange = squid_color(area)
            score = max(float(cv2.matchTemplate(orange, template, cv2.TM_CCOEFF_NORMED).max())
                        for template in (self.browser_badges if browser else self.badges))
            if score >= .62:
                owners.append(seat)
        return remaining, tuple(owners)


def squid_color(hsv):
    return cv2.inRange(hsv, (0, 50, 92), (23, 255, 255)) | cv2.inRange(
        hsv, (171, 50, 92), (179, 255, 255)
    )


def retry_bets(frame, bet_rects, bets, target):
    """Use the pot to select only a uniquely corroborated single-seat correction."""
    gap = target - sum(bet or 0 for bet in bets)
    if not gap:
        return bets
    candidates = []
    for seat, (rect, amount) in enumerate(zip(bet_rects, bets)):
        expected = (amount or 0) + gap
        if expected <= 0 or len(str(expected)) > 5:
            continue
        mask = digit_mask(crop(frame, rect), "bet")
        if cv2.countNonZero(mask) < 10:
            continue
        # Retry uncertain fields first. A short single-digit chip is unlikely to
        # be the missing three- or four-digit contribution.
        columns = np.where(mask.any(axis=0))[0]
        width = int(columns[-1] - columns[0] + 1)
        if not 5*len(str(expected)) <= width <= 10*len(str(expected)) + 5:
            continue
        ink = cv2.copyMakeBorder(255-cv2.resize(mask, None, fx=3, fy=3), 15, 15, 15, 15,
                                 cv2.BORDER_CONSTANT, value=255)
        modes = (7, 8) if amount is None else (8,)
        if any(read_single(ink, mode) == str(expected) for mode in modes):
            candidates.append((seat, expected))
    if len(candidates) == 1:
        index, amount = candidates[0]
        bets[index] = amount
    return bets


def read_single(white_background, mode=7):
    return pytesseract.image_to_string(
        white_background, config=f"--psm {mode} -c tessedit_char_whitelist=0123456789", timeout=1
    ).strip()


def split_pot_components(frame):
    """Read the two displayed pools on the full-height showdown layout."""
    if browser_chrome(frame):
        return ()
    positions = ((215, 286, 274, 309), (305, 286, 365, 309))
    amounts = read_fields(frame, [(rect, "pot-base") for rect in positions])
    return tuple(amounts) if all(amounts) else ()


@lru_cache(maxsize=1)
def moving_chip_template():
    data = (ROOT / "moving_chip_reference.png").read_bytes()
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def covered_stacks(frame, stack_rects):
    chip = moving_chip_template()
    height, width = chip.shape[:2]
    covered = set()
    for seat, (x0, y0, x1, y1) in enumerate(stack_rects):
        margin = 5
        area = frame[y0-margin:y1+margin, x0:x1]
        match = cv2.matchTemplate(area, chip, cv2.TM_CCOEFF_NORMED)
        _, score, _, (x, y) = cv2.minMaxLoc(match)
        middle = x + width/2
        if (score >= .65 and margin <= y+height/2 < y1-y0+margin
                and abs(middle-(x1-x0)/2) <= 25):
            covered.add(seat)
    return covered


def table_wagers(frame):
    """Read just the street contributions and the two amounts needed to check them."""
    # Some compact captures show a dark band where other captures have browser controls.
    footer = frame[935:958, 45:510]
    compact = browser_chrome(frame) or (36 <= float(footer.mean()) <= 53 and footer.std() < 12)
    rects = WAGER_BETS_COMPACT if compact else BETS
    total_rect, base_rect = ((244, 248, 313, 269), (263, 278, 312, 299)) if compact else (TOTAL, BASE)
    values = read_fields(frame, [(rect, "bet") for rect in rects] +
                         [(total_rect, "pot-total"), (base_rect, "pot-base")])
    bets, total, base = values[:-2], values[-2], values[-1]
    if total is None or base is None or total < base:
        return None
    bets = retry_bets(frame, rects, bets, total-base)
    return bets if sum(amount or 0 for amount in bets) + base == total else None


def table_numbers(frame, facing_bet=False, retry=False, stack_seats=range(9)):
    browser = browser_chrome(frame)
    stack_rects = STACKS_WITH_BROWSER if browser else STACKS
    bet_rects = BETS_WITH_BROWSER if browser else BETS
    stack_color = "stack-browser" if browser else "stack"
    covered = covered_stacks(frame, stack_rects)
    fields = [(rect, "covered" if seat in covered else stack_color)
              for seat, rect in enumerate(stack_rects)] + [(rect, "bet") for rect in bet_rects]
    fields += [((244, 248, 313, 269) if browser else TOTAL, "pot-total"),
               ((263, 278, 312, 299) if browser else BASE, "pot-base")]
    if facing_bet:
        fields.append((CALL, "call"))
    values = read_fields(frame, fields)
    stacks, bets = values[:9], values[9:18]
    if retry:
        for seat in stack_seats:
            if stacks[seat] is not None or seat in covered:
                continue
            mask = digit_mask(crop(frame, stack_rects[seat]), stack_color)
            if cv2.countNonZero(mask) < 12:
                continue
            ink = cv2.copyMakeBorder(255-cv2.resize(mask, None, fx=3, fy=3), 15, 15, 15, 15,
                                     cv2.BORDER_CONSTANT, value=255)
            candidate = read_single(ink)
            if candidate.isascii() and candidate.isdigit() and len(candidate) <= 6:
                stacks[seat] = int(candidate)
    total, base = values[18:20]
    call = values[20] if facing_bet else 0
    if facing_bet and retry and call is None:
        mask = cv2.inRange(crop(frame, CALL), (145, 145, 145), (255, 255, 255))
        ink = cv2.copyMakeBorder(255-cv2.resize(mask, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST),
                                 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255)
        candidate = read_single(ink)
        if candidate.isascii() and candidate.isdigit():
            call = int(candidate)
    if retry and total is not None and base is not None and total >= base:
        bets = retry_bets(frame, bet_rects, bets, total-base)
    balanced = total is not None and base is not None and sum(b or 0 for b in bets) + base == total
    return stacks, bets, total, base, call, balanced
