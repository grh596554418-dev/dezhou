"""Local Windows capture comparison. Only a temporary test swatch is sampled."""

import argparse
from contextlib import closing
import ctypes
from ctypes import wintypes
from importlib import metadata
import json
from math import ceil
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns


WARMUP = 2
SAMPLES = 24


def latency(ns):
    if not ns:
        return None
    return {"median_ms": round(median(ns)/1e6, 3),
            "p95_ms": round(sorted(ns)[ceil(len(ns)*.95)-1]/1e6, 3)}


def measure(paint, grab, rgb):
    """Measure capture and RGB conversion separately from rendering and validation."""
    grabs, ready = [], []
    missing = wrong = warmup_errors = 0
    for i in range(WARMUP + SAMPLES):
        expected = (40+6*i, 35, 90)
        size = paint(expected)
        start = perf_counter_ns()
        shot = grab()
        captured = perf_counter_ns()
        if shot is None:
            error = True
        else:
            with closing(rgb(shot)) as image:
                converted = perf_counter_ns()
                # Check every pixel, counting a stale or torn capture as a wrong frame.
                error = (image.mode != "RGB" or image.size != size or
                         image.getextrema() != tuple((v, v) for v in expected))
        if i < WARMUP:
            warmup_errors += int(error)
        else:
            grabs.append(captured-start)
            if shot is None:
                missing += 1
            else:
                ready.append(converted-start)
                wrong += int(error)
        del shot
    failures = wrong + missing
    return dict(status="ok" if not failures else "mismatch", samples=SAMPLES,
                correct=SAMPLES-failures, wrong=wrong, missing=missing,
                error_rate=failures/SAMPLES, warmup_errors=warmup_errors,
                grab=latency(grabs), grab_to_rgb=latency(ready))


def painter(window, region):
    user32 = ctypes.windll.user32
    ancestor = user32.GetAncestor
    ancestor.argtypes, ancestor.restype = (wintypes.HWND, wintypes.UINT), wintypes.HWND
    at_point = user32.WindowFromPoint
    at_point.argtypes, at_point.restype = (wintypes.POINT,), wintypes.HWND
    owner = ancestor(window.winfo_id(), 2)
    left, top, right, bottom = region
    if not owner:
        raise RuntimeError("Test window unavailable")

    def paint(expected):
        window.configure(bg="#%02x%02x%02x" % expected)
        window.update()
        if not window.winfo_viewable() or ctypes.windll.dwmapi.DwmFlush() != 0:
            raise RuntimeError("Test window not ready")
        if not (window.winfo_rootx() < left < right < window.winfo_rootx()+window.winfo_width()
                and window.winfo_rooty() < top < bottom < window.winfo_rooty()+window.winfo_height()):
            raise RuntimeError("Test window moved")
        for x in (left, (left+right)//2, right-1):
            for y in (top, (top+bottom)//2, bottom-1):
                if ancestor(at_point(wintypes.POINT(x, y)), 2) != owner:
                    raise RuntimeError("Test window covered")
        return right-left, bottom-top
    return paint


def run(*, mss_only=False):
    if sys.platform != "win32":
        return {"status": "unsupported_platform"}
    ctypes.windll.kernel32.SetErrorMode(0x8003)
    ctypes.windll.user32.SetProcessDPIAware()
    import tkinter as tk
    from mss import mss
    from PIL import Image

    window = tk.Tk()
    try:
        window.withdraw()
        window.overrideredirect(True)
        width = min(540, window.winfo_screenwidth()-40)
        height = min(900, window.winfo_screenheight()-40)
        if min(width, height) < 32:
            raise RuntimeError("Insufficient screen space")
        window.geometry(f"{width+16}x{height+16}+8+8")
        window.attributes("-topmost", True)
        window.configure(bg="#28235a")
        window.deiconify()
        window.update()
        # Keep all four edges inside the solid client area, even on rounded windows.
        left, top = window.winfo_rootx()+8, window.winfo_rooty()+8
        region = left, top, left+width, top+height
        if left < 0 or top < 0 or region[2] > window.winfo_screenwidth() or region[3] > window.winfo_screenheight():
            raise RuntimeError("Test window outside primary display")
        paint = painter(window, region)
        report = dict(size=[width, height], warmup=WARMUP, samples=SAMPLES, saved_images=0,
                      mss_version=metadata.version("mss"))
        with mss() as camera:
            report["mss"] = measure(paint, lambda: camera.grab(region),
                                    lambda frame: Image.frombytes("RGB", frame.size, frame.rgb))
        if mss_only:
            report["dxcam"] = {"status": "disabled"}
        else:
            try:
                report["dxcam_version"] = metadata.version("dxcam")
            except metadata.PackageNotFoundError:
                report["dxcam"] = {"status": "not_installed"}
            else:
                if report["dxcam_version"] != "0.3.0":
                    report["dxcam"] = {"status": "unsupported_version"}
                else:
                    try:
                        import dxcam
                        camera = dxcam.create(region=region, output_color="RGB")
                        try:
                            report["dxcam"] = measure(paint, lambda: camera.grab(
                                region=region, new_frame_only=False), Image.fromarray)
                        finally:
                            camera.release()
                    except Exception as exc:
                        report["dxcam"] = {"status": "failed", "error": type(exc).__name__}
        report["status"] = ("ok" if report["mss"]["status"] == "ok" and
                            report["dxcam"]["status"] in {"ok", "not_installed", "disabled"}
                            else "check_failed")
        return report
    finally:
        window.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, nargs="?", help="optional JSON report")
    parser.add_argument("--mss-only", action="store_true")
    args = parser.parse_args()
    if args.report and args.report.suffix.lower() != ".json":
        parser.error("Expected a .json output file")
    try:
        report = run(mss_only=args.mss_only)
    except Exception as exc:
        report = {"status": "failed", "error": type(exc).__name__}
    payload = json.dumps(report, ensure_ascii=True, allow_nan=False, indent=2)
    print(payload)
    if args.report:
        args.report.write_text(payload+"\n", encoding="utf-8")
    return 0 if report["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
