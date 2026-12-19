"""Extra read-only table and settlement cues for dated offline replay sources."""

from dataclasses import replace

import cv2
import numpy as np

from .calibration import H5_831
from .cue160 import COMPACT_POT, encoded_compact
from .h5_831 import board_cards, hero_card_backs, table_geometry
from .money85 import KEYS as MONEY_KEYS, supplement
from .observation import Field
from .replay_evidence import (ROOM, room_glyphs, action_labels, auto_play_seats, cue_templates, detail, gray_crop, receipt_templates,
                              recover_encoded_money, room_number, showdown_seats, stack_candidates, supplemental_stack_candidates,
                              table_transfers, undealt_overlays, winner_nets)
from .vision import LegacyVision, normalized, score_template


TERMINAL = {"full": (249, 261, 307, 277), "compact": (249, 251, 307, 267)}
LOBBY = (34, 908, 519, 939)


def supplemental_money_fields(frame, geometry, fields):
    if all(fields[key].value is not None for key in MONEY_KEYS):
        return fields
    return supplement(frame, geometry, fields, recover_encoded_money(frame, geometry))


def add_supplemental_stacks(frame,geometry,fields):
    for seat, visible in enumerate(undealt_overlays(frame,geometry),1):
        stack=fields.get(f"seat.{seat}.stack",Field())
        if visible and stack.value==0 and stack.confidence>=.78:
            fields[f"seat.{seat}.not_dealt"]=Field(True,.88,reason="buy_in_or_approval_overlay_zero_stack")
    for seat,amount in enumerate(supplemental_stack_candidates(frame,geometry),1):
        if amount is not None:
            fields[f"seat.{seat}.stack_supplement"]=Field(amount,.82,reason="confirmed_compact_stack_digits")

def nickname_signature(frame, geometry, seat):
    """Compact white-ink continuity cue, never a name or a replacement signal."""
    from .h5_names import name_ink, name_rect

    x, y, right, bottom = name_rect(seat, geometry)
    # Same vertical band as OCR. Remove the outer edges of the nameplate.
    ink = name_ink(frame[y+4:bottom-7, x+3:right-3])
    if np.count_nonzero(ink[:, 24:-24] >= 48) < 8:
        return None
    signature = cv2.resize(ink, (24, 5), interpolation=cv2.INTER_AREA)
    if signature.std() < 6:
        return None
    return signature.tobytes().hex()


class RoomBoundary:
    """Isolate a new lineup without inferring any unreadable room number."""
    def __init__(self):
        self.anchor = None

    @staticmethod
    def _ink(frame,geometry):
        # Keep soft edges before the binary glyph threshold. Compare each
        # digit cell separately so four stable digits cannot hide two changes.
        x,y,_,bottom = ROOM[geometry]
        gray = gray_crop(frame,(x if geometry=="compact" else x-2,y,x+41,bottom))
        background = cv2.morphologyEx(gray,cv2.MORPH_OPEN,np.ones((7,7),np.uint8))
        ink = cv2.subtract(gray,background).astype(np.float32)
        cells = cv2.resize(ink,(42,18),interpolation=cv2.INTER_AREA).reshape(18,6,7)
        norms = np.linalg.norm(cells,axis=(0,2),keepdims=True)
        return cells/np.maximum(norms,1.)

    def changed(self,frame,geometry):
        x,y,_,bottom = ROOM[geometry]
        lock = detail(gray_crop(frame,(x-17,y,x-2,bottom)))
        if score_template(lock,receipt_templates()[f"lock_{geometry}"])<.78:
            return False
        digits = room_glyphs(frame,geometry)
        if len(digits)!=6:
            return False
        current = np.array(digits,dtype=np.float32)
        if self.anchor is None:
            self.anchor = current,self._ink(frame,geometry)
            return False
        # Compression and transient dimming change the thresholded outlines
        # of several digits at once. Require independent soft-ink changes too.
        anchor,ink = self.anchor
        changed = np.abs(current-anchor).mean(axis=(1,2))/255. > .14
        if np.count_nonzero(changed)<2:
            return False
        fresh = self._ink(frame,geometry)
        similarity = np.sum(ink*fresh,axis=(0,2))
        if np.count_nonzero(changed & (similarity < .92))<2:
            return False
        self.anchor = current,fresh
        return True


class ReplayVision(LegacyVision):
    def __init__(self, layout, templates, tesseract, content_rect, *, read_table_id=True, nickname_ocr=False):
        super().__init__(layout, templates, tesseract, content_rect, read_table_id=read_table_id)
        self.replay_cues = cue_templates()
        self.nickname_ocr = nickname_ocr
        self.room_boundary = RoomBoundary()
        if nickname_ocr:
            self.nickname_seats = set(range(1, 10))

    def _read_frame(self, frame, cal, size, frame_id, source_id, capture_ns):
        base = super()._read_frame(frame, cal, size, frame_id, source_id, capture_ns)
        fields = dict(base.fields)

        def mark(name, value, confidence, reason):
            fields[name] = Field(value, confidence, reason=reason)

        if base.status != "ok":
            region = gray_crop(frame, (185, 348, 360, 514))
            if score_template(region, receipt_templates()["squid_settlement_sprite"]) >= .91:
                mark("hand.squid_settlement_animation", True, .93, "squid_settlement_sprite")
            central = frame[150:750, 60:500]
            lobby_anchor = detail(gray_crop(frame, LOBBY))
            lobby = (np.min(central, axis=2) > 215).mean() >= .58 and max(
                score_template(lobby_anchor, self.replay_cues[key]) for key in ("lobby", "lobby_video")) >= .80
            if lobby:
                self.room_boundary = RoomBoundary()
            mark("surface", "lobby" if lobby else None, .93 if lobby else 0., "lobby_navigation_anchor")
            return replace(base, fields=fields, status="lobby" if lobby else base.status)

        geometry = (base.fields["layout.table_variant"].value if self.layout == H5_831
                    else table_geometry(frame))
        mark("surface", "table" if geometry else None, .90 if geometry else 0., "table_ribbon_and_felt")
        if not geometry:
            return replace(base, fields=fields, status="table_layout_unconfirmed")
        if self.layout != H5_831 and self.read_table_id:
            room, confidence = room_number(frame, geometry, self.replay_cues)
            mark("table_id", room, confidence, "room_digits_and_segments" if room else "room_unconfirmed")
        elif self.nickname_ocr and not self.read_table_id and self.layout==H5_831:
            # The desktop ledger does not depend on a visible room number.
            # Keep this cue separate for identity continuity only.
            room, confidence = room_number(frame,geometry,self.replay_cues)
            if room and confidence>=.78:
                mark("identity.table_id",room,confidence,"room_digits_and_segments")
            if self.room_boundary.changed(frame,geometry):
                mark("identity.room_change",True,.78,"multiple_room_glyphs_changed")
            for seat in range(1, 10):
                if fields[f"seat.{seat}.occupied"].value is False:
                    continue
                signature = nickname_signature(frame, geometry, seat)
                if signature:
                    mark(f"seat.{seat}.nickname_signature", signature, .90, "nickname_ink_continuity")
        if self.nickname_ocr and self.nickname_seats:
            from .h5_names import name_rect, ocr_names

            occupied = {seat for seat in self.nickname_seats
                        if fields[f"seat.{seat}.occupied"].value is True
                        or fields[f"seat.{seat}.name"].value is not None
                        or f"seat.{seat}.avatar_signature" in fields}
            self.nickname_seats.difference_update(occupied)
            seats = sorted(seat for seat in occupied if fields[f"seat.{seat}.name"].value is None)
            if seats:
                for seat, name in ocr_names(frame, geometry, seats).items():
                    fields[f"seat.{seat}.name"] = Field(name, .78, name_rect(seat, geometry), "nickname_ocr")
        mark("hero.card_backs", hero_card_backs(frame), .90, "paired_red_dealt_card_backs")
        labels = action_labels(frame, geometry)
        mark("hand.action_labels", labels, .86, "seat_ribbon_or_avatar_text")
        mark("hand.auto_play", auto_play_seats(frame,geometry), .90, "avatar_auto_play_banner")
        if self.layout==H5_831 and size!=(831,1475):
            fields = supplemental_money_fields(frame,geometry,fields)
        if self.layout == H5_831:
            from .pot236 import calibrate
            calibrate(frame, geometry, fields)
            if geometry and fields.get("seat.1.bet",Field()).value is None:
                from .collect237 import empty_plates
                if empty_plates(frame, geometry):
                    mark("hand.empty_wagers237", True, .91, "clear_felt_all_wager_plates")
        add_supplemental_stacks(frame,geometry,fields)
        for seat, candidate in enumerate(stack_candidates(frame, geometry), 1):
            key = f"seat.{seat}.stack_candidate"
            if candidate is None:
                fields[key] = fields.get(f"seat.{seat}.stack", Field())
            else:
                mark(key, candidate, .82, "replay_stack_digits")
        if self.layout==H5_831 and geometry=="compact":
            from .redplate140 import invalidate
            invalidate(frame,fields)
        if self.layout==H5_831:
            from .stack238 import check
            check(frame,geometry,fields)
        caption = detail(gray_crop(frame, TERMINAL[geometry]))
        marker = score_template(caption, self.replay_cues[f"settlement_{geometry}"])
        if marker < .88 and encoded_compact(self.layout, size, geometry, frame_id, source_id):
            marker = score_template(caption, COMPACT_POT)
        mark("hand.settlement_banner", marker >= .88, .93,
             "settlement_caption_template" if marker >= .88 else "no_settlement_caption")
        if marker >= .88:
            mark("hero.to_act", None, 0., "settlement_clears_action")
            mark("hand.winner_nets", winner_nets(frame, geometry), .86, "signed_winner_net_digits")
            if geometry == "full":
                transfers = table_transfers(frame)
                if transfers:
                    mark("hand.external_transfers", transfers, .90, "balanced_signed_seat_amounts")

        from .wager240 import retry
        retry(frame,self.layout,geometry,fields)
        if self.layout != H5_831:
            board_cards(frame, geometry, Field, fields)
        cards = [fields[f"board.{slot}"].value for slot in range(1, 6)]
        if geometry == "full" and all(isinstance(card, str) for card in cards):
            mark("hand.showdown_seats", showdown_seats(frame, labels), .86, "showdown_faces_or_muck_text")
        return replace(base, fields=fields)
