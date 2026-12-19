"""Offline screenshot and video inspection with a state cleared on end/error."""

from dataclasses import asdict
from pathlib import Path
from time import monotonic_ns

import cv2
from PIL import Image

from .capture import CaptureError
from .state import StateTracker
from .vision import LegacyVision


def offline_frames(path, start, step):
    if not path.exists():
        raise CaptureError("missing_file", str(path))
    if path.is_dir() or path.suffix.lower() == ".png":
        files = sorted(path.glob("*")) if path.is_dir() else [path]
        files = [file for file in files if file.is_file() and file.suffix.lower() == ".png"]
        for index in range(start, len(files), step):
            file = files[index]
            with Image.open(file, formats=("PNG",)) as image:
                # Copy the decodable image before releasing the source handle.
                yield index, monotonic_ns(), image.copy(), str(file), "read_time"
        return
    if path.suffix.lower() not in {".mp4", ".avi", ".mov", ".mkv"}:
        raise CaptureError("unsupported_media", "Expected a PNG, a PNG directory, or a supported video.")
    video = cv2.VideoCapture(str(path))
    try:
        fps = video.get(cv2.CAP_PROP_FPS)
        if not video.isOpened() or not 0 < fps < 500:
            raise CaptureError("decode_failed", f"Unable to open video: {path}")
        index = start
        if start and not video.set(cv2.CAP_PROP_POS_FRAMES, start):
            raise CaptureError("seek_failed", "Could not seek to the requested frame.")
        total = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        while not total or index < total:
            success, frame = video.read()
            if not success:
                if total and index < total:
                    raise CaptureError("decode_failed", f"Video decoding stopped at frame {index}.")
                return
            yield index, round(index*1_000_000_000/fps), Image.fromarray(
                cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), str(path), "video_offset"
            for _ in range(step-1):
                if not video.grab():
                    return
            index += step
    finally:
        video.release()


def inspect(path: Path, *, layout, content_rect, templates, tesseract, start, step, limit, emit):
    tracker = StateTracker()
    count = 0
    calibrated = 0
    frames = offline_frames(path, start, step)
    try:
        vision = LegacyVision(layout, templates, tesseract, content_rect)
        for index, timestamp, image, filename, time_basis in frames:
            with image:
                observation = vision.read(image, f"{filename}:{index}", str(path.resolve()), timestamp)
            state = tracker.apply(observation)
            calibrated += observation.status == "ok"
            emit({"status": observation.status, "index": index, "time_basis": time_basis,
                  "observation": asdict(observation), "state": asdict(state)})
            count += 1
            if limit is not None and count >= limit:
                break
        if not count:
            raise CaptureError("no_frames", "No readable frames in the selected range.")
        emit({"status": "end", "frames": count, "state": asdict(tracker.invalidate("end"))})
        return 0 if calibrated else 2
    except (CaptureError, OSError, ValueError) as exc:
        status = exc.status if isinstance(exc, CaptureError) else "decode_or_setup_failed"
        emit({"status": status, "message": str(exc), "frames": count,
              "state": asdict(tracker.invalidate(status))})
        return 2
    finally:
        frames.close()
