"""Command-line surface for the stage 0 tools."""

import argparse
import json
import math
from pathlib import Path
from time import monotonic_ns

from . import __version__
from .audit import audit
from .capture import AdbSource, CaptureError, LocalPngSource
from .calibration import LAYOUTS
from .rules import DEFAULT_RULES, load_rules


def emit(record):
    # Keep output portable across PowerShell 5, UTF-8 terminals and file redirection.
    print(json.dumps(record, ensure_ascii=True), flush=True)


def timeout_seconds(text):
    seconds = float(text)
    if not math.isfinite(seconds) or not 0 < seconds <= 300:
        raise argparse.ArgumentTypeError("timeout must be in (0, 300] seconds")
    return seconds


def run_capture(source, timeout, single=False):
    count = 0
    try:
        source.open()
        while True:
            frame = source.read(monotonic_ns() + int(timeout * 1_000_000_000))
            emit({"status": "ok", "frame": frame.metadata()})
            count += 1
            if single:
                return 0
    except CaptureError as exc:
        if exc.status == "end":
            emit({"status": "end", "frames": count})
            return 0
        emit({"status": exc.status, "message": str(exc), "frames": count, **exc.details})
        return 2
    finally:
        source.close()


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m poker_ai_pro",
                                     description="Offline-first frame and evidence tools.")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    replay = commands.add_parser("replay", help="Read one PNG or a directory of PNG frames.")
    replay.add_argument("path", type=Path)
    replay.add_argument("--timeout", type=timeout_seconds, default=5.0)
    vision = commands.add_parser("inspect", help="Offline H5 vision and frame-by-frame hand state.")
    vision.add_argument("path", type=Path)
    vision.add_argument("--layout", choices=LAYOUTS, required=True)
    vision.add_argument("--content-rect", type=int, nargs=4, metavar=("X", "Y", "W", "H"))
    vision.add_argument("--templates", type=Path, help="Optional local recorder template directory.")
    vision.add_argument("--tesseract", help="Optional Tesseract executable.")
    vision.add_argument("--start", type=int, default=0, help="Zero-based starting frame or file index.")
    vision.add_argument("--step", type=int, default=1)
    vision.add_argument("--limit", type=int)
    evaluate = commands.add_parser("evaluate", help="Compare vision with manually transcribed labels.")
    evaluate.add_argument("labels", type=Path)
    evaluate.add_argument("--recordings", type=Path, required=True)
    evaluate.add_argument("--screenshots", type=Path, required=True)
    evaluate.add_argument("--templates", type=Path)
    evaluate.add_argument("--tesseract")
    evaluate.add_argument("--layout", choices=LAYOUTS)
    adb = commands.add_parser("adb-probe", help="Capture a single frame on an explicitly selected device.")
    adb.add_argument("--serial", help="Exact serial chosen by the user.")
    adb.add_argument("--allow-capture", action="store_true",
                     help="Declare that the platform allows this screenshot.")
    adb.add_argument("--adb", default="adb", help="ADB executable path.")
    adb.add_argument("--timeout", type=timeout_seconds, default=5.0)
    rules = commands.add_parser("rules", help="Load and validate the stage 0 table rules.")
    rules.add_argument("--config", type=Path, default=DEFAULT_RULES)
    check = commands.add_parser("audit", help="Read-only audit of SQLite databases and ZIP containers.")
    check.add_argument("paths", type=Path, nargs="*")
    check.add_argument("--original-zip", type=Path, help="Independent original uploaded ZIP, if available.")
    options = parser.parse_args(argv)

    if options.command == "replay":
        return run_capture(LocalPngSource(options.path), options.timeout)
    if options.command == "inspect":
        if options.start < 0 or options.step < 1 or options.limit is not None and options.limit < 1:
            parser.error("inspect requires start >= 0, step >= 1 and limit >= 1")
        try:
            from .inspection import inspect
        except ImportError as exc:
            emit({"status": "vision_dependency_missing", "message": str(exc)})
            return 2
        return inspect(options.path, layout=options.layout, content_rect=options.content_rect,
                       templates=options.templates, tesseract=options.tesseract, start=options.start,
                       step=options.step, limit=options.limit, emit=emit)
    if options.command == "evaluate":
        try:
            from .evaluation import evaluate
            result = evaluate(options.labels, options.recordings, options.screenshots,
                              options.templates, options.tesseract, layout_override=options.layout)
        except (ImportError, OSError, ValueError, KeyError, TypeError) as exc:
            emit({"status": "evaluation_failed", "message": str(exc)})
            return 2
        emit(result)
        return 2 if result["unavailable"] or not result["cases"] else 0
    if options.command == "adb-probe":
        return run_capture(AdbSource(options.serial, options.allow_capture, options.adb),
                           options.timeout, single=True)
    if options.command == "rules":
        try:
            config = load_rules(options.config)
        except (OSError, ValueError) as exc:
            emit({"status": "invalid_config", "message": str(exc)})
            return 2
        emit({"status": "ok", "config": config, "advice": None})
        return 0

    if not options.paths and options.original_zip is None:
        parser.error("audit requires a source path or --original-zip")
    report = audit(options.paths, options.original_zip)
    emit(report)
    return 0 if report["structural_audit"] == "ok" else 2
