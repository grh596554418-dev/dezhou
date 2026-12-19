"""Explicit legacy H5 profiles projected from visible portrait content."""

from dataclasses import dataclass

from .input_size import TARGET_SIZE


REFERENCE_SIZE = (556, 984)
NATIVE_LAYOUT = "native-ldplayer"
H5_831 = "h5-831"
H5_ENCODED_SIZE = (834, 1478)
LAYOUTS = ("legacy-h5-full", "legacy-h5-compact", H5_831)


class CalibrationError(ValueError):
    """A frame cannot be used with the requested profile."""


@dataclass(frozen=True, slots=True)
class Calibration:
    layout: str
    content_rect: tuple[int, int, int, int]

    @property
    def id(self):
        return self.layout + ":" + ",".join(map(str, self.content_rect))

    @classmethod
    def from_size(cls, layout, width, height, content_rect=None):
        if layout == NATIVE_LAYOUT:
            if (width, height) != TARGET_SIZE:
                raise CalibrationError(f"Current native frame must be {TARGET_SIZE[0]} x {TARGET_SIZE[1]}.")
            raise CalibrationError("Native table calibration awaits original tabletop samples.")
        if layout not in LAYOUTS:
            raise CalibrationError("Select a calibrated H5 layout. Native LDPlayer calibration is unavailable.")
        if layout == H5_831:
            content_rect = tuple(content_rect) if content_rect is not None else None
            full = (0, 0, width, height)
            if (width, height) == TARGET_SIZE and content_rect in (None, full):
                return cls(layout, full)
            if (width, height) == H5_ENCODED_SIZE and content_rect == full:
                return cls(layout, full)
            raise CalibrationError("Use 831 x 1475 PNG or explicitly registered 834 x 1478 replay geometry.")
        x, y, w, h = content_rect if content_rect is not None else (0, 0, width, height)
        if min(x, y) < 0 or min(w, h) <= 0 or x+w > width or y+h > height:
            raise CalibrationError("Content rectangle lies outside the source image.")
        target_ratio = TARGET_SIZE[0] / TARGET_SIZE[1]
        if abs(w/h / target_ratio - 1) > .008:
            raise CalibrationError("Visible content must have the configured portrait aspect ratio.")
        return cls(layout, (x, y, w, h))

    def roi(self, reference_rect):
        x, y, w, h = self.content_rect
        sx, sy = w / REFERENCE_SIZE[0], h / REFERENCE_SIZE[1]
        x0, y0, x1, y1 = reference_rect
        return x+round(x0*sx), y+round(y0*sy), x+round(x1*sx), y+round(y1*sy)
