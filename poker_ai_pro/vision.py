"""Read-only adapter for the project's observed H5 layouts and templates."""

from contextlib import ExitStack, closing
from pathlib import Path
import re
import shutil

import cv2
import numpy as np
import pytesseract
from table_reader import (BASE, BETS, SQUIDS, STACKS, STACKS_WITH_BROWSER, TOTAL,
                          WAGER_BETS_COMPACT, SquidReader, covered_stacks, crop,
                          digit_mask, read_fields, retry_bets, squid_color)

from . import h5_831, h5_names, h5_stacks
from .calibration import Calibration, CalibrationError, H5_831, REFERENCE_SIZE
from .input_size import TARGET_SIZE
from .observation import Field, Observation


ROOT = Path(__file__).resolve().parent.parent
PROFILE_ASSETS = Path(__file__).parent / "legacy_h5"
SEATS = ((278, 743), (447, 554), (447, 397), (447, 243), (324, 153),
         (228, 153), (109, 243), (109, 397), (109, 554))
RANK = re.compile(r"[2-9TJQKA][cdhs]")
CARD_MARK = (27, 5, 41, 13)


def normalized(image, content_rect=None):
    """A single owned BGR canvas shared by basic and replay readers for this call."""
    rect = content_rect or (0, 0, *image.size)
    with ExitStack() as stack:
        rgb = image if image.mode == "RGB" else stack.enter_context(closing(image.convert("RGB")))
        if tuple(rect) != (0, 0, *image.size):
            x, y, width, height = rect
            rgb = stack.enter_context(closing(rgb.crop((x, y, x+width, y+height))))
        # Area interpolation is independent in each channel. Reorder the
        # smaller image after reduction, avoiding a full-size strided copy.
        canvas = cv2.resize(np.asarray(rgb), REFERENCE_SIZE, interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)


def load_image(path, flag=cv2.IMREAD_GRAYSCALE):
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), flag)
    if image is None:
        raise ValueError(f"Unreadable template: {path}")
    return image


def load_cards(directory):
    return {path.stem: load_image(path) for path in sorted(directory.glob("*.png"))
            if RANK.fullmatch(path.stem)}


def felt_fraction(region):
    hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
    return float(np.count_nonzero(cv2.inRange(hsv, (65, 75, 40), (107, 255, 220)))) / hsv[:,:,0].size


def score_template(region, template):
    if min(region.shape[0]-template.shape[0], region.shape[1]-template.shape[1]) < 0:
        return 0.0
    return float(cv2.matchTemplate(region, template, cv2.TM_CCOEFF_NORMED).max())


def suit(region):
    # Sample the colored ink in the card corner. A dim or contaminated patch is unknown.
    sample = region[5:27, 3:21]
    gray = cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY)
    pixels = sample[gray < 150]
    if len(pixels) < 14:
        return None
    b, g, r = pixels.mean(axis=0)
    if r > 145 and r-max(b, g) > 55:
        return "h"
    if b > 145 and b-max(r, g) > 40:
        return "d"
    if g > 85 and g-r > 23 and g-b > 15:
        return "c"
    if max(b, g, r) < 106 and max(b, g, r)-min(b, g, r) < 24:
        return "s"
    return None


def empty_seat(frame, rect):
    area = crop(frame, rect)
    if felt_fraction(area) < .72:
        return False
    gray = cv2.cvtColor(area, cv2.COLOR_BGR2GRAY)
    mask = gray > max(160, int(np.median(gray))+55)
    height, width = mask.shape
    ink = mask.astype(np.uint8)
    horizontal = cv2.boxFilter(ink, cv2.CV_16U, (13, 1), normalize=False)
    vertical = cv2.boxFilter(ink, cv2.CV_16U, (1, 13), normalize=False)
    for y, x in np.argwhere((horizontal >= 11) & (vertical >= 11)):
        if 8 <= y < height-8 and 8 <= x < width-8:
            corners = (mask[y-6:y-3, x-6:x-3], mask[y+4:y+7, x+4:x+7])
            if not any(corner.any() for corner in corners):
                return True
    return False


TURN_BUTTONS = ((174, 768), (278, 737), (380, 768))
MULTI_TURN_BUTTONS = ((180, 733), (278, 703), (375, 733))
TURN_BUTTON_RECT = (155, 689, 400, 787)
_RING_ROW, _RING_COL = np.ogrid[-23:24, -23:24]
CALL_BUTTON_RING = (14**2 <= _RING_ROW**2+_RING_COL**2) & (_RING_ROW**2+_RING_COL**2 <= 22**2)


def blue_control_pixels(hue, saturation, value):
    return (saturation > 120) & (value > 112) & (hue >= 94) & (hue <= 114)


def compact_turn(frame):
    """Read compact H5 action controls, with no persistence between frames."""
    left_edge, top_edge = TURN_BUTTON_RECT[:2]
    hsv = cv2.cvtColor(crop(frame, TURN_BUTTON_RECT), cv2.COLOR_BGR2HSV)

    def colors(center, radius):
        x, y = center[0]-left_edge, center[1]-top_edge
        hue, saturation, value = np.moveaxis(hsv[y-radius:y+radius, x-radius:x+radius], 2, 0)
        red = (saturation > 105) & (value > 95) & ((hue < 12) | (hue > 166))
        blue = blue_control_pixels(hue, saturation, value)
        gray = (saturation < 35) & (value >= 90) & (value <= 218)
        green = (saturation > 100) & (value >= 100) & (hue >= 35) & (hue <= 85)
        return tuple(float(mask.mean()) for mask in (red, blue, gray, green))

    signals = {}
    for positions, radius in ((TURN_BUTTONS, 19), (MULTI_TURN_BUTTONS, 14)):
        left, middle, right = (colors(center, radius) for center in positions)
        right_active = max(right[1], right[3]) >= .70
        if not right_active and positions == MULTI_TURN_BUTTONS and right[1] >= .45:
            x, y = positions[2][0]-left_edge, positions[2][1]-top_edge
            hue, sat, val = np.moveaxis(hsv[y-23:y+24, x-23:x+24], 2, 0)
            right_active = blue_control_pixels(hue, sat, val)[CALL_BUTTON_RING].mean() >= .85
        if left[0] >= .70 and middle[1] >= .70 and right_active:
            signals[True] = "colored_fold_wager_and_call_or_check"
        if min(left[2], right[2]) >= .78 and middle[1] < .10:
            signals[False] = "gray_preselect_controls"
    if len(signals) == 1:
        value, reason = next(iter(signals.items()))
        return value, .85, reason
    return None, 0., "action_controls_unconfirmed"


def _call_digits199(top, glyphs):
    """A wide digit must not disappear while a shorter suffix is accepted."""
    gray = cv2.cvtColor(top, cv2.COLOR_BGR2GRAY)
    mask = cv2.inRange(gray, 162, 255)
    bounds = dict(height_range=(8,15), width_range=(2,11), area_range=(10,90))
    full = h5_831.column_glyphs(mask, **bounds)
    if len(full) == len(glyphs):
        amount = h5_831.white_number(top)
        return amount if amount is not None and len(str(amount)) == len(glyphs) else None
    if not 1 <= len(full) <= 4 or sum(np.count_nonzero(g) for _,_,g in full) != cv2.countNonZero(mask):
        return None
    # A one-pixel halo can exceed the ten-pixel template width. Re-segment
    # with independent cutoffs, then use the same classifier on every digit.
    readings = []
    for cutoff in (168, 172, 176, 180, 184):
        binary = cv2.inRange(gray, cutoff, 255)
        image = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
        parts = h5_831.white_glyphs(image)
        if (len(parts) != len(full)
                or sum(np.count_nonzero(g) for g in parts) != cv2.countNonZero(binary)):
            continue
        amount = h5_831.white_number(image)
        if amount is not None and len(str(amount)) == len(full):
            readings.append(amount)
    return readings[0] if len(readings) >= 3 and len(set(readings)) == 1 else None


def call_button_amount(frame):
    matches = []
    for x, y in (TURN_BUTTONS[2], MULTI_TURN_BUTTONS[2]):
        button = crop(frame, (x-21, y-20, x+22, y+20))
        hsv = cv2.cvtColor(button, cv2.COLOR_BGR2HSV)
        if blue_control_pixels(*np.moveaxis(hsv, 2, 0)).mean() < .70:
            continue
        rect = (x-21, y-15, x+22, y+1)
        top = crop(frame, rect)
        glyphs = h5_831.white_glyphs(top)
        # The amount has a separate lower caption. Reject a solitary label and clipped glyphs.
        lower = crop(frame, (x-16, y+3, x+17, y+16))
        label_ink = np.count_nonzero(lower.min(axis=2) > 157)
        if not 1 <= len(glyphs) <= 4 or label_ink < 20:
            continue
        ink = (cv2.cvtColor(top, cv2.COLOR_BGR2GRAY) > 162).astype(np.uint8)
        left, _, width, _ = cv2.boundingRect(ink)
        if abs(left+width/2-top.shape[1]/2) > 5:
            continue
        amount = _call_digits199(top, glyphs)
        if amount is not None and amount > 0 and len(glyphs) <= len(str(amount)) <= 4:
            matches.append((amount, rect))
    return matches[0] if len(matches) == 1 else (None, TURN_BUTTON_RECT)


def compact_bottom_avatar_visible(frame):
    core = crop(frame, (264, 691, 292, 717))
    flanks = ((235, 689, 245, 721), (311, 689, 321, 721))
    return (felt_fraction(core) < .45
            and min(felt_fraction(crop(frame, rect)) for rect in flanks) >= .45
            and cv2.cvtColor(core, cv2.COLOR_BGR2GRAY).std() >= 8)


def h5_squid_readings(frame, make, fields, geometry):
    """Locate the avatar strip independently of a transient center overlay."""
    if geometry is None:
        scores = []
        for variant in ("compact", "full"):
            boxes = h5_stacks.stack_boxes(variant)
            found = sum(h5_stacks.stack_value(crop(frame, rect)) is not None
                        for rect in boxes[1:])
            scores.append((found, variant))
        (best, variant), (second, _) = sorted(scores, reverse=True)
        geometry = variant if best >= 5 and best-second >= 2 else None
        if (geometry is None and variant == "compact" and best >= 2 and second == 0
                and compact_bottom_avatar_visible(frame)
                and h5_831.compact_bottom_squid_pixels(frame) >= 55):
            fields["squid.seat.1"] = make("present", .88, h5_831.COMPACT_BOTTOM_HEAD,
                                          "exposed_squid_head")
    if geometry is None:
        return
    compact_bottom_avatar = (
        geometry == "compact"
        and (fields.get("seat.1.occupied", Field()).value is None
             or fields["seat.1.occupied"].reason == "compact_spectator_stack")
        and compact_bottom_avatar_visible(frame)
    )
    local = fields.copy()
    for seat, (sx, sy) in enumerate(h5_stacks.CENTERS[geometry], 1):
        key = f"seat.{seat}.occupied"
        if key in local and local[key].value is not None:
            continue
        if seat == 1 and geometry == "compact":
            sx, sy = 278, 744
        x, y = sx, sy-40
        center = crop(frame, (x-14, y-13, x+14, y+13))
        left = crop(frame, (x-43, y-16, x-33, y+16))
        right = crop(frame, (x+33, y-16, x+43, y+16))
        visible = (felt_fraction(center) < .42 and
                   min(felt_fraction(left), felt_fraction(right)) >= .65
                   and cv2.cvtColor(center, cv2.COLOR_BGR2GRAY).std() >= 8)
        local[key] = Field(True if visible else None, .82 if visible else 0,
                           reason="avatar_core_and_felt_flanks")
    h5_831.squid(frame, make, local, geometry, compact_bottom_avatar=compact_bottom_avatar)
    fields.update((key, item) for key, item in local.items() if key.startswith("squid."))


class LegacyVision:
    def __init__(self, layout, external_templates=None, tesseract=None, content_rect=None, *, read_table_id=True):
        self.read_table_id = read_table_id
        self.layout = layout
        self.content_rect = content_rect
        self.compact = layout == "legacy-h5-compact"
        executable = tesseract or shutil.which("tesseract")
        if executable is None:
            installed = Path("C:/Program Files/Tesseract-OCR/tesseract.exe")
            executable = str(installed) if installed.is_file() else None
        self.ocr_available = executable is not None
        if executable is not None:
            pytesseract.pytesseract.tesseract_cmd = executable
        self.dealer_template = load_image(ROOT / "dealer_button_reference.png")
        self.squid = SquidReader()
        self.room_templates = {
            path.stem.split("-")[1]: load_image(path)
            for path in sorted(PROFILE_ASSETS.glob(f"{'compact' if self.compact else 'full'}-*.png"))
        }
        self.counter_variants = [(number, template) for number, template in (
            self.squid.browser_counters if self.compact else self.squid.counters).items()]
        if self.compact:
            self.counter_variants.extend((int(path.stem[-1]), load_image(path, cv2.IMREAD_COLOR))
                                         for path in sorted(PROFILE_ASSETS.glob("counter-*.png")))
        self.board_templates = load_cards(ROOT / "assistant_board_templates")
        self.hero_templates = {}
        if external_templates:
            self.hero_templates = load_cards(external_templates / "hero")
            if self.compact:
                self.board_templates = load_cards(external_templates)

    def read(self, image, frame_id, source_id, capture_ns, *, canonical=None):
        width, height = image.size
        try:
            cal = Calibration.from_size(self.layout, width, height, self.content_rect)
        except CalibrationError as exc:
            return Observation(frame_id, source_id, capture_ns, "unverified",
                               {"layout": Field(reason=str(exc))}, "calibration_required")
        if canonical is not None and cal.content_rect == (0, 0, width, height):
            if (not isinstance(canonical, np.ndarray) or canonical.dtype != np.uint8
                    or canonical.shape != (*REFERENCE_SIZE[::-1], 3)):
                raise ValueError("Invalid shared recognition canvas")
            frame = canonical
        else:
            frame = normalized(image, cal.content_rect)
        return self._read_frame(frame, cal, image.size, frame_id, source_id, capture_ns)

    def _read_frame(self, frame, cal, size, frame_id, source_id, capture_ns):
        x, y, w, h = cal.content_rect

        def make(value, confidence, rect, reason):
            return Field(value, confidence, cal.roi(rect), reason)

        if (felt_fraction(frame[315:375, 170:385]) < .70
                or felt_fraction(frame[640:674, 190:365]) < .45):
            fields = {"layout": Field(reason="felt_anchor_mismatch")}
            if self.layout == H5_831:
                h5_squid_readings(frame, make, fields, h5_831.table_geometry(frame))
            return Observation(frame_id, source_id, capture_ns, cal.id, fields, "layout_mismatch")

        fields = {"layout": Field(self.layout, .90, (x, y, x+w, y+h), "legacy_felt_anchors")}
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self._dealer(gray, fields, make)
        geometry = h5_831.table_geometry(frame) if self.layout == H5_831 else None
        if geometry:
            # Resolve H5 faces first. The older template grid remains necessary
            # only for uncertain slots, before the duplicate-card checks.
            h5_831.board_cards(frame, geometry, make, fields,
                               fallback=lambda: self._cards(frame, gray, fields, make))
        else:
            self._cards(frame, gray, fields, make)
            self._numbers(frame, fields, make)
        if self.layout == H5_831:
            panels = h5_831.hero_panels(frame) if geometry == "full" else ()
            lower_hero = bool(panels and 775 <= panels[0][1] <= 790)
            h5_stacks.read_stacks(frame, geometry, make, fields, lower_hero=lower_hero)
            spectator_stack = (249, 732, 308, 755)
            if (geometry == "compact" and fields["seat.1.occupied"].value is None
                    and felt_fraction(crop(frame, (258, 691, 298, 725))) < .45):
                stack = h5_stacks.plate_value(crop(frame, spectator_stack))
                if stack is not None:
                    fields["seat.1.stack"] = make(stack, .90, spectator_stack, "compact_spectator_stack")
                    fields["seat.1.occupied"] = make(True, .90, spectator_stack, "compact_spectator_stack")
            avatar_centers = ((x, y-40) for x, y in h5_stacks.CENTERS["compact"][1:]) if geometry == "compact" else (
                SEATS[1:] if geometry == "full" else ())
            for seat, (x, y) in enumerate(avatar_centers, 2):
                key = f"seat.{seat}.occupied"
                avatar = (x-25, y-22, x+25, y+22)
                if fields[key].value is None and empty_seat(frame, avatar):
                    fields[key] = make(False, .85, avatar, "empty_seat_icon")
            if geometry == "compact" and fields["seat.1.occupied"].value is None:
                bottom_avatar = (253, 682, 303, 726)
                if empty_seat(frame, bottom_avatar):
                    fields["seat.1.occupied"] = make(False, .85, bottom_avatar, "empty_seat_icon")
            fields["layout.table_variant"] = make(geometry, .90 if geometry else 0,
                                                   (240, 244, 320, 284), "pot_ribbon_edges")
            if geometry and self.read_table_id:
                from .replay_evidence import ROOM, cue_templates, room_number
                room, confidence = room_number(frame, geometry, cue_templates())
                fields["table_id"] = make(room, confidence, ROOM[geometry],
                                          "room_digits_and_segments" if room else "room_unconfirmed")
            h5_831.money(frame, make, fields, self.ocr_available, geometry,
                         alternate_total_reader=h5_stacks.stack_value if lower_hero else None,
                         encoded=size != (831, 1475))
            h5_squid_readings(frame, make, fields, geometry)
            centers = ((278, 704), *((x, y-40) for x, y in h5_stacks.CENTERS["compact"][1:])) if (
                geometry == "compact") else SEATS if geometry == "full" else ()
            for seat, (ax, ay) in enumerate(centers, 1):
                if fields[f"seat.{seat}.occupied"].value is False:
                    continue
                rect = (ax-23, ay-19, ax+24, ay+20)
                avatar = crop(frame, rect)
                if felt_fraction(avatar) > .55:
                    continue
                texture = crop(gray, rect)
                flanks = np.column_stack((texture[:, :10], texture[:, -10:]))
                signature = cv2.resize(flanks, (10, 12), interpolation=cv2.INTER_AREA)
                if signature.std() >= 6:
                    fields[f"seat.{seat}.avatar_signature"] = make(signature.tobytes().hex(), .87, rect,
                                                                 "avatar_side_texture")
            h5_names.read_names(frame, geometry, make, fields, getattr(self, "nickname_seats", range(1, 10)))
            h5_831.hero_cards(frame, make, fields, panels=panels if geometry == "full" else None)
            board = {fields[f"board.{slot}"].value for slot in range(1, 6)} - {None, False}
            for slot in (1, 2):
                key = f"hero.{slot}"
                if fields[key].value in board:
                    fields[key] = Field(None, 0, fields[key].roi, "duplicate_card")
        else:
            self._squid(frame, fields, make)
        if self.layout == H5_831 or self.compact and (w, h) == TARGET_SIZE:
            value, confidence, reason = compact_turn(frame)
            fields["hero.to_act"] = make(value, confidence, TURN_BUTTON_RECT, reason)
            # Preserve the archived field schema without running button OCR.
            fields["hero.call_cost"] = make(None, 0, TURN_BUTTON_RECT, "button_price_disabled")
        if self.layout == H5_831:
            from .hero60 import mark
            mark(frame, fields, geometry, make)
        calibration_id = cal.id
        if self.layout == H5_831:
            calibration_id += ":"+(geometry or "unconfirmed")
        return Observation(frame_id, source_id, capture_ns, calibration_id, fields)

    def _dealer(self, gray, fields, make):
        candidates = []
        for seat, (x, y) in enumerate(SEATS, 1):
            # The viewer-avatar slot can sit above the exposed cards in compact frames.
            rect = (max(0, x-75), y-32 if seat == 1 else y+12,
                    x+75, y+86 if seat != 1 else y+84)
            candidates.append((score_template(crop(gray, rect), self.dealer_template), seat, rect))
        first, second = sorted(candidates, reverse=True)[:2]
        value = first[1] if first[0] >= .83 and first[0]-second[0] >= .035 else None
        fields["dealer"] = make(value, first[0] if value else 0, first[2],
                                "button_template" if value else "button_missing_or_ambiguous")

    def _card(self, frame, gray, rect, templates, make):
        region = crop(frame, rect)
        blank = crop(region, CARD_MARK)
        if np.median(blank) < 112 or np.median(np.ptp(blank, axis=2)) > 34:
            if felt_fraction(region) >= .67:
                return make(False, .90, rect, "clear_felt")
            return make(None, 0, rect, "covered_or_animating")
        rank_scores = {}
        for name, template in templates.items():
            h, w = template.shape
            local = crop(gray, rect)[:h, :w]
            score = score_template(local, template)
            rank_scores[name[0]] = max(rank_scores.get(name[0], 0.0), score)
        ranked = sorted(((score, name) for name, score in rank_scores.items()), reverse=True)
        color = suit(region)
        if (len(ranked) >= 2 and ranked[0][0] >= .85
                and ranked[0][0]-ranked[1][0] >= .035 and color):
            return make(ranked[0][1]+color, ranked[0][0], rect, "rank_template_and_suit_color")
        return make(None, 0, rect, "rank_or_suit_unconfirmed" if ranked else "card_templates_missing")

    def _cards(self, frame, gray, fields, make):
        xs = (161, 208, 256, 303, 351) if self.compact else (158, 207, 256, 305, 354)
        y = 414 if self.compact else 427
        board = [self._card(frame, gray, (x, y, x+46, y+66), self.board_templates, make) for x in xs]
        hero = [self._card(frame, gray, (x, 760, x+44, 826), self.hero_templates, make)
                for x in (232, 282)]
        cards = board + hero
        labels = [field.value for field in cards if isinstance(field.value, str)]
        duplicates = {card for card in labels if labels.count(card) > 1}
        for index, field in enumerate(cards):
            key = f"board.{index+1}" if index < 5 else f"hero.{index-4}"
            fields[key] = Field(None, 0, field.roi, "duplicate_card") if field.value in duplicates else field

    def _room_number(self, frame, fields, make, room):
        if not self.read_table_id:
            return
        room_image = cv2.cvtColor(crop(frame, room), cv2.COLOR_BGR2GRAY)
        identifiers = []
        for name, template in self.room_templates.items():
            score = score_template(room_image, template)
            spans = np.linspace(2, 42, 7, dtype=int)
            matching_all = all(score_template(room_image[:, a:b], template[:, a:b]) >= .85
                               for a, b in zip(spans, spans[1:]))
            if score >= .94 and matching_all:
                identifiers.append((name, score))
        table_id, confidence = identifiers[0] if len(identifiers) == 1 else (None, 0)
        fields["table_id"] = make(table_id, confidence, room,
                                  "known_room_template" if table_id else "room_unconfirmed")

    def _numbers(self, frame, fields, make):
        bets = WAGER_BETS_COMPACT if self.compact else BETS
        stacks = STACKS_WITH_BROWSER if self.compact else STACKS
        total, base = ((244, 248, 313, 269), (263, 278, 312, 299)) if self.compact else (TOTAL, BASE)
        room = (259, 482, 303, 497) if self.compact else (258, 497, 301, 515)
        if self.layout == H5_831:
            self._room_number(frame, fields, make, room)
            return
        covered = covered_stacks(frame, stacks)
        stack_color = "stack-browser" if self.compact else "stack"
        numeric = [(r, "covered" if i in covered else stack_color) for i, r in enumerate(stacks)]
        numeric += [(r, "bet") for r in bets] + [(total, "pot-total"), (base, "pot-base")]
        try:
            if not self.ocr_available:
                raise RuntimeError("OCR unavailable")
            values = read_fields(frame, numeric)
            displayed, collected = values[18:]
            wagers = values[9:18]
            if displayed is not None and collected is not None and displayed >= collected:
                wagers = retry_bets(frame, bets, wagers, displayed-collected)
            balanced = (displayed is not None and collected is not None
                        and sum(value or 0 for value in wagers)+collected == displayed)
            problem = "pot_unreconciled" if displayed is not None or collected is not None else "pot_not_visible"
        except (RuntimeError, pytesseract.TesseractError):
            values = [None]*20
            displayed = collected = None
            wagers = [None]*9
            balanced = False
            problem = "ocr_unavailable_or_timeout"
        self._room_number(frame, fields, make, room)
        for name, value, rect in (("pot.total", displayed, total), ("pot.collected", collected, base)):
            fields[name] = make(value if balanced else None, .90 if balanced else 0,
                                rect, "displayed_and_reconciled" if balanced else problem)
        for index, (stack, wager, stack_rect, bet_rect) in enumerate(zip(values, wagers, stacks, bets), 1):
            prefix = f"seat.{index}."
            x, y = SEATS[index-1]
            avatar = (x-25, y-22, x+25, y+22)
            empty = index != 1 and empty_seat(frame, avatar)
            fields[prefix+"stack"] = make(stack, .85 if stack is not None else 0, stack_rect,
                                           "stack_digits" if stack is not None else "covered_or_unreadable")
            if empty and stack is None:
                fields[prefix+"occupied"] = make(False, .85, avatar, "empty_seat_icon")
            elif stack is not None and not empty:
                fields[prefix+"occupied"] = make(True, .85, stack_rect, "stack_visible")
            else:
                fields[prefix+"occupied"] = make(None, 0, avatar, "seat_unconfirmed")
            unmarked = balanced and wager is None and not np.any(digit_mask(crop(frame, bet_rect), "bet"))
            amount = wager if balanced else None
            fields[prefix+"bet"] = make(0 if unmarked else amount, .90 if unmarked or amount is not None else 0,
                                         bet_rect, "no_visible_chips" if unmarked else
                                         "displayed_and_reconciled" if amount is not None else problem)

    def _squid(self, frame, fields, make):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        counter = (75, 64, 94, 84) if self.compact else (79, 66, 97, 84)
        pixels = crop(frame, counter).astype(np.float32)
        distances = {}
        for count, template in self.counter_variants:
            distance = float(np.abs(pixels-template).mean())
            distances[count] = min(distances.get(count, 255), distance)
        ranked = sorted((distance, count) for count, distance in distances.items())
        counts = ranked[0][1] if ranked and ranked[0][0] < 16 and (
            len(ranked) == 1 or ranked[1][0]-ranked[0][0] >= 1.5) else None
        fields["squid.remaining"] = make(counts, .88 if counts is not None else 0, counter,
                                         "counter_template" if counts is not None else "counter_missing_or_ambiguous")
        offsets = (0, -19, -14, -10, -6, -6, -10, -14, -19) if self.compact else (0,)*9
        templates = self.squid.browser_badges if self.compact else self.squid.badges
        for seat, ((x, y), offset) in enumerate(zip(SQUIDS, offsets), 1):
            y += offset
            rect = (x-16, y-7, x+37, y+28) if self.compact else (x-7, y-7, x+29, y+27)
            mask = squid_color(crop(hsv, rect))
            score = max(score_template(mask, template) for template in templates)
            visible = fields[f"seat.{seat}.occupied"].value is True
            value = None
            if counts is not None and score >= .65:
                value = "present"
            elif counts is not None and visible and score < .30 and np.count_nonzero(mask) < 22:
                value = "absent"
            fields[f"squid.seat.{seat}"] = make(value, score if value == "present" else .80 if value else 0,
                                               rect, "badge_match" if value == "present" else
                                               "clear_badge_area" if value == "absent" else "badge_unconfirmed")
