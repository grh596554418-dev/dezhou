"""Feed a caller-selected H5 window region into the offline reader."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter_ns

from PIL import Image

from .calibration import Calibration, CalibrationError, H5_831, H5_ENCODED_SIZE, LAYOUTS
from .replay_cues import ReplayVision
from .state import StateTracker


def inspect_window(source, rect, crop_output=None):
    with Image.open(source, formats=("PNG", "JPEG")) as window:
        # Use the existing portrait bounds and aspect check before projection.
        region = Calibration.from_size(LAYOUTS[0], *window.size, rect)
        x, y, width, height = region.content_rect
        with window.crop((x, y, x+width, y+height)) as crop:
            if crop_output is not None:
                crop.save(crop_output, format="PNG")
            projected = crop.resize(H5_ENCODED_SIZE, Image.Resampling.BICUBIC)
        window_size = window.size

    with projected:
        reader = ReplayVision(H5_831, None, None, (0, 0, *H5_ENCODED_SIZE))
        captured = perf_counter_ns()
        observation = reader.read(projected, "desktop-still:1", str(source.resolve()), captured)
        vision_ms = (perf_counter_ns()-captured)/1_000_000
    state = StateTracker().apply(observation)
    return {
        "source": str(source.resolve()),
        "window_size": window_size,
        "content_rect": region.content_rect,
        "reader_projection_size": H5_ENCODED_SIZE,
        "vision_ms": round(vision_ms, 1),
        "observation": asdict(observation),
        "state": asdict(state),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--content-rect", nargs=4, type=int, required=True,
                        metavar=("X", "Y", "WIDTH", "HEIGHT"))
    parser.add_argument("--crop-output", type=Path)
    args = parser.parse_args()
    try:
        if args.crop_output and args.crop_output.resolve() == args.source.resolve():
            raise ValueError("Choose a crop output separate from the original image.")
        result = inspect_window(args.source, args.content_rect, args.crop_output)
    except (OSError, CalibrationError, ValueError) as exc:
        print(json.dumps({"status": "desktop_input_unconfirmed", "reason": str(exc)}))
        return 2
    print(json.dumps(result, indent=2))
    return 0 if result["observation"]["status"] in {"ok", "lobby"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
