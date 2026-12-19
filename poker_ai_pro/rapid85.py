"""Optional offline OCR cross-check of small, pre-cropped RGB text lines.

Each job is (key, "number" or "name", PIL image, template value or None).
The template is always preserved. Candidates are diagnostic only.
"""
from base64 import b64decode, b64encode, urlsafe_b64encode
from hashlib import sha256
from importlib import metadata
from importlib.machinery import PathFinder
import json
from math import isfinite
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter


PINS = {"onnxruntime": "1.20.1", "rapidocr_onnxruntime": "1.4.4"}
MODEL = "rapidocr_onnxruntime/models/ch_PP-OCRv4_rec_infer.onnx"
MAX_LINES = 64


def _roots():
    # Read metadata only. Never probe the native engine by importing it here.
    paths = []
    for name, pin in PINS.items():
        dist = metadata.distribution(name)
        if dist.version != pin:
            raise ValueError("unsupported_version")
        paths.append(str(Path(dist.locate_file("")).resolve()))
    return paths


def _verify(roots):
    """Check the exact import paths and wheel files before either native import."""
    if len(roots) != len(PINS):
        raise ValueError("missing_path")
    for root, (name, pin) in zip(roots, PINS.items()):
        dist, = metadata.distributions(name=name, path=[root])
        init = f"{name}/__init__.py"
        spec = PathFinder.find_spec(name, roots)
        if (name in sys.modules or dist.version != pin or not spec or
                Path(spec.origin).resolve() != Path(root, init).resolve()):
            raise ValueError("unsupported_installation")
        records = {str(f): f for f in dist.files or ()}
        required = [init]
        if name == "rapidocr_onnxruntime":
            required.append(MODEL)
        elif sys.platform == "win32":
            required.extend("onnxruntime/capi/" + file for file in (
                "onnxruntime.dll", "onnxruntime_providers_shared.dll", "onnxruntime_pybind11_state.pyd"))
        for key in required:
            entry = records.get(key)
            if not entry or not entry.hash or entry.hash.mode != "sha256":
                raise ValueError("missing_record")
            digest = sha256(Path(root, key).read_bytes()).digest()
            if urlsafe_b64encode(digest).decode().rstrip("=") != entry.hash.value:
                raise ValueError("package_file_changed")


def _worker(roots):
    if __name__ != "__main__" or not sys.flags.isolated or not sys.flags.no_site:
        raise RuntimeError("Isolated worker required")
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetErrorMode(0x8003)

    def offline(event, args):
        if event.startswith("socket."):
            raise PermissionError("Local recognition only")

    sys.addaudithook(offline)
    # Windows communicate() writes stdin synchronously. Drain the bounded request
    # before loading native code so a hung runtime cannot block the timeout.
    crops = json.load(sys.stdin)
    import sysconfig
    # -I -S ignores PYTHONPATH and startup hooks. Re-add only the selected package
    # directories in order, then the interpreter's normal dependency directory.
    _verify(roots)
    sys.path[:0] = list(dict.fromkeys(roots))
    sys.path.extend(dict.fromkeys([sysconfig.get_path("purelib"), sysconfig.get_path("platlib")]))
    import onnxruntime
    onnxruntime.disable_telemetry_events()
    from rapidocr_onnxruntime.ch_ppocr_rec import TextRecognizer
    import numpy as np

    recognizer = TextRecognizer(dict(model_path=str(Path(roots[1], MODEL)),
                                    rec_img_shape=[3, 48, 320], rec_batch_num=6,
                                    use_cuda=False, use_dml=False,
                                    intra_op_num_threads=1, inter_op_num_threads=1))
    inputs = []
    for w, h, raw in crops:
        rgb = np.frombuffer(b64decode(raw, validate=True), dtype=np.uint8).reshape(h, w, 3)
        inputs.append(rgb[:, :, ::-1].copy())
    items, _ = recognizer(inputs)
    print(json.dumps(items, allow_nan=False, ensure_ascii=True))


def _encode(image):
    w, h = image.size
    if not (1 <= w <= 768 and 1 <= h <= 192 and w <= 32*h):
        raise ValueError("expected_small_crop")
    with image.convert("RGB") as rgb:
        return [w, h, b64encode(rgb.tobytes()).decode("ascii")]


def _evaluate(row, text, score):
    if (not isinstance(text, str) or type(score) not in (float, int) or not 0 <= score <= 1):
        raise ValueError("invalid_response")
    candidate = None
    if row["kind"] == "number":
        if re.fullmatch(r"0|[1-9][0-9]{0,8}", text):
            candidate = int(text)
    elif text and text.strip() == text:
        candidate = text
    template = row["template"]
    comparison = ("missing" if candidate is None else "unverified" if template is None
                  else "agree" if template == candidate else "conflict")
    return dict(row, text=text, score=score, candidate=candidate, comparison=comparison)


def compare(crops, *, timeout=8.0):
    """One time-bounded subprocess per batch. No disk images or identity updates."""
    start = perf_counter()
    rows, images, keys = [], [], set()

    def result(status, *, versions=None):
        return dict(status=status, elapsed_ms=round(1000*(perf_counter()-start), 2),
                    versions=versions or {}, rows=rows,
                    conflicts=[r["key"] for r in rows if r["comparison"] == "conflict"])

    if type(timeout) not in (float, int) or not isfinite(timeout) or timeout <= 0:
        return result("invalid_input")
    try:
        for key, kind, image, template in crops:
            if (not isinstance(key, str) or not key or key in keys or kind not in ("number", "name")
                    or len(rows) >= MAX_LINES or template is not None and (
                        (kind == "number" and (type(template) is not int or template < 0))
                        or (kind == "name" and not isinstance(template, str)))):
                return result("invalid_input")
            keys.add(key)
            rows.append(dict(key=key, kind=kind, template=template, text=None, candidate=None,
                             score=None, comparison="missing"))
            images.append(_encode(image))
    except (TypeError, ValueError, AttributeError, OSError):
        return result("invalid_input")
    if not rows:
        return result("empty")
    try:
        roots = _roots()
    except (metadata.PackageNotFoundError, OSError):
        return result("unavailable")
    except ValueError:
        return result("unsupported_version")
    try:
        worker = [sys.executable, "-I", "-S", "-B", "-X", "utf8",
                  str(Path(__file__).resolve()), "--worker", *roots]
        payload = json.dumps(images).encode("ascii")
        remaining = timeout - (perf_counter()-start)
        if remaining <= 0:
            return result("timeout")
        proc = subprocess.run(worker, input=payload, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, timeout=remaining, check=False,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if proc.returncode:
            return result("worker_failed")
        items = json.loads(proc.stdout)
        if not isinstance(items, list) or len(items) != len(rows):
            return result("invalid_response")
        rows = [_evaluate(row, *item) for row, item in zip(rows, items)]
    except subprocess.TimeoutExpired:
        return result("timeout")
    except (OSError, subprocess.SubprocessError):
        return result("worker_failed")
    except (TypeError, ValueError, OverflowError):
        return result("invalid_response")
    return result("ok", versions=PINS.copy())


if __name__ == "__main__" and sys.argv[1:2] == ["--worker"]:
    _worker(sys.argv[2:])
