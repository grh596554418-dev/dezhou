"""Read immutable frames from local PNGs or an explicitly allowed ADB probe."""

from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import struct
import subprocess
from time import monotonic_ns
from typing import Protocol

from PIL import Image


from .input_size import TARGET_SIZE

PNG_LIMIT = 32 * 1024 * 1024


class CaptureError(Exception):
    def __init__(self, status, message, **details):
        super().__init__(message)
        self.status = status
        self.details = details


@dataclass(frozen=True, slots=True)
class Frame:
    id: str
    source_id: str
    monotonic_ns: int
    wall_utc: str
    width: int
    height: int
    content_rect: tuple[int, int, int, int]
    pixels: bytes = field(repr=False)
    file: str | None = None

    def metadata(self):
        return {
            "id": self.id, "source_id": self.source_id, "monotonic_ns": self.monotonic_ns,
            "wall_utc": self.wall_utc, "width": self.width, "height": self.height,
            "content_rect": self.content_rect, "content_rect_basis": "full_image_uncalibrated",
            "pixel_format": "RGB8", "file": self.file,
        }


class FrameSource(Protocol):
    def open(self) -> None: ...
    def read(self, deadline: int) -> Frame: ...
    def close(self) -> None: ...


def remaining_seconds(deadline):
    seconds = (deadline - monotonic_ns()) / 1_000_000_000
    if seconds <= 0:
        raise CaptureError("timeout", "Frame read deadline expired.")
    return seconds


def decode_png(data, source_id, index, deadline, file=None):
    remaining_seconds(deadline)
    if len(data) > PNG_LIMIT:
        raise CaptureError("decode_failed", "PNG exceeds the 32 MiB input limit.")
    try:
        with Image.open(BytesIO(data), formats=("PNG",)) as image:
            width, height = image.size
            if image.size != TARGET_SIZE:
                raise CaptureError("unsupported_size", f"Expected portrait frame {TARGET_SIZE[0]} x {TARGET_SIZE[1]}.",
                                   actual=[width, height], expected=TARGET_SIZE)
            if getattr(image, "n_frames", 1) != 1:
                raise CaptureError("decode_failed", "Expected a single-image PNG.")
            image.verify()
        with Image.open(BytesIO(data), formats=("PNG",)) as image, image.convert("RGB") as rgb:
            pixels = rgb.tobytes()
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError, struct.error) as exc:
        raise CaptureError("decode_failed", f"Invalid PNG: {exc}") from exc
    remaining_seconds(deadline)
    return Frame(f"{source_id}:{index}", source_id, monotonic_ns(),
                 datetime.now(timezone.utc).isoformat(), width, height,
                 (0, 0, width, height), pixels, file)


class LocalPngSource:
    def __init__(self, path: Path):
        self.path = path.resolve()
        self.source_id = "png-" + sha256(str(self.path).encode()).hexdigest()[:16]
        self.files = None
        self.index = 0
        self.last_frame_ns = -1

    def open(self):
        try:
            if self.path.is_dir():
                files = sorted((p for p in self.path.iterdir()
                                if p.is_file() and p.suffix.casefold() == ".png"),
                               key=lambda p: p.name)
                if not files:
                    raise CaptureError("no_frames", "The directory contains no PNG files.")
            elif self.path.is_file():
                files = [self.path]
            else:
                raise CaptureError("missing_file", f"Path not found: {self.path}")
        except OSError as exc:
            raise CaptureError("io_error", str(exc)) from exc
        self.files = files
        self.index = 0
        self.last_frame_ns = -1

    def read(self, deadline):
        if self.files is None:
            raise CaptureError("not_open", "Frame source is closed.")
        if self.index == len(self.files):
            raise CaptureError("end", "No more frames.")
        remaining_seconds(deadline)
        file = self.files[self.index]
        try:
            with file.open("rb") as stream:
                data = stream.read(PNG_LIMIT + 1)
        except FileNotFoundError as exc:
            raise CaptureError("missing_file", str(file)) from exc
        except OSError as exc:
            raise CaptureError("io_error", str(exc)) from exc
        frame = decode_png(data, self.source_id, self.index + 1, deadline, str(file))
        # A coarse platform clock can return the same tick for successive reads.
        if frame.monotonic_ns <= self.last_frame_ns:
            frame = replace(frame, monotonic_ns=self.last_frame_ns + 1)
        self.last_frame_ns = frame.monotonic_ns
        self.index += 1
        return frame

    def close(self):
        self.files = None


class AdbSource:
    def __init__(self, serial, allow_capture=False, adb="adb", runner=subprocess.run):
        self.serial = serial
        self.allow_capture = allow_capture
        self.adb = adb
        self.runner = runner
        self.opened = False
        self.index = 0

    def open(self):
        if not self.allow_capture:
            raise CaptureError("permission_unknown", "Explicit platform capture permission is required.")
        self.opened = True
        self.index = 0

    def _command(self, args, deadline):
        try:
            result = self.runner([self.adb, *args], capture_output=True, check=False,
                                 timeout=remaining_seconds(deadline))
        except subprocess.TimeoutExpired as exc:
            raise CaptureError("timeout", "ADB command exceeded the frame deadline.") from exc
        except FileNotFoundError as exc:
            raise CaptureError("adb_unavailable", f"ADB executable not found: {self.adb}") from exc
        except OSError as exc:
            raise CaptureError("adb_error", str(exc)) from exc
        if result.returncode:
            error = (result.stderr or result.stdout).decode("utf-8", "replace").strip()[:500]
            detail = error.casefold()
            if "unauthorized" in detail or "permission" in detail:
                status = "permission_unknown"
            elif "more than one" in detail or "multiple devices" in detail:
                status = "multiple_devices"
            elif any(term in detail for term in ("offline", "not found", "no devices", "closed", "disconnect")):
                status = "disconnected"
            else:
                status = "adb_error"
            raise CaptureError(status, error or "ADB command failed.")
        return result.stdout

    def read(self, deadline):
        if not self.opened:
            raise CaptureError("not_open", "ADB source is closed.")
        if not self.serial:
            raise CaptureError("selection_required", "Select an explicit device serial before capture.")
        devices = {}
        output = self._command(["devices", "-l"], deadline).decode("utf-8", "replace")
        for line in output.splitlines():
            columns = line.split()
            if len(columns) >= 2 and not line.startswith(("*", "List of devices")):
                devices[columns[0]] = columns[1]
        state = devices.get(self.serial)
        if state in {"unauthorized", "no"}:
            raise CaptureError("permission_unknown", "Selected device is not authorized.")
        if state is None:
            status = "device_missing" if self.index == 0 else "disconnected"
            raise CaptureError(status, "Selected serial is absent from ADB device list.")
        if state != "device":
            raise CaptureError("disconnected", f"Selected device is {state}.")
        data = self._command(["-s", self.serial, "exec-out", "screencap", "-p"], deadline)
        frame = decode_png(data, f"adb:{self.serial}", self.index + 1, deadline)
        self.index += 1
        return frame

    def close(self):
        self.opened = False
