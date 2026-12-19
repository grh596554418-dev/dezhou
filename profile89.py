"""Compare v88 and this checkout on the same continuous and sparse MP4 frames."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
import os
from pathlib import Path, PurePosixPath
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from zipfile import ZipFile


HERE = Path(__file__).resolve().parent
FIELDS = (
    "surface", "dealer", "layout.table_variant", "hero.to_act", "hero.call_cost", "hero.card_backs",
    "hero.1", "hero.2", "pot.total", "pot.collected", "hand.action_labels", "hand.auto_play",
    "hand.settlement_banner", "squid.remaining", *(f"board.{i}" for i in range(1, 6)),
    *(f"squid.seat.{s}" for s in range(1, 10)),
    *(f"seat.{s}.{k}" for s in range(1, 10) for k in ("occupied", "stack", "bet", "not_dealt")))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def restore(source, output):
    """Stage only checked reader code and templates. Never copy a database."""
    def stage(read):
        manifest = read("SHA256SUMS.txt")
        for line in manifest.decode("utf8").splitlines():
            checksum, key = line.split("  ", 1)
            parts = PurePosixPath(key).parts
            if not (parts[0] in ("poker_ai_pro", "assistant_board_templates", "assistant_name_templates",
                                 "assistant_squid_templates") or len(parts) == 1
                    and (key.endswith("_reference.png") or key in ("table_reader.py", "assistant_digit_templates.npz"))):
                continue
            target = output.joinpath(*parts)
            require(".." not in parts and ":" not in key and "\\" not in key
                    and target.resolve().is_relative_to(output) and target.suffix != ".sqlite", key)
            data = read(key)
            require(sha256(data).hexdigest() == checksum, f"v88 file differs: {key}")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        return sha256(manifest).hexdigest()
    if source.is_dir():
        return stage(lambda key: (source/key).read_bytes())
    with ZipFile(source) as archive:
        return stage(archive.read)


def select(project, count, all_frames):
    ref = json.loads((HERE/"poker_ai_pro_reports"/"accept74.json").read_bytes())
    requests = {}
    for label, start in (("a", 304), ("b", 118)):
        source, = (project/"poker_ai_pro_reports").glob("*v47_final_"+label)
        video = project/"live_recordings"/source.name.split("_full")[0]/"video.mp4"
        metadata = list(map(json.loads, (source/"frames.jsonl").read_bytes().splitlines()))
        with video.open("rb") as stream:
            content = sha256()
            for block in iter(lambda: stream.read(1024*1024), b""):
                content.update(block)
        checksum = content.hexdigest()
        candidates = sorted(int(r["key"].split("_")[0][1:]) for r in ref["runs"] if r["key"].startswith(label))
        if all_frames:
            candidates = sorted(row["input_snapshot"]["replay"]["frame"]
                                for row in map(json.loads, (source/"panel.p2g54.jsonl").read_bytes().splitlines())
                                if row["ledger_status"] == "READY")
            # Excluded by the v81 action queue audit, not a valid decision frame.
            candidates = [i for i in candidates if (label, i) != ("b", 4931)]
        for mode, indices in (("continuous", range(start, start+count)), ("sparse", candidates)):
            frames = []
            for i in indices:
                row = metadata[i]
                require(row["frame"] == i and row["source_sha256"] == checksum, (label, i))
                stamp = row["capture_ns"]
                require(not frames or i > frames[-1][0] and stamp > frames[-1][1], "Non-monotonic source")
                frames.append([i, stamp])
            requests[f"{label}_{mode}"] = dict(video=str(video), sha256=checksum, frames=frames)
    require(sum(len(v["frames"]) for k, v in requests.items() if k.endswith("sparse")) ==
            (407 if all_frames else 24), "Unexpected number of decision frames")
    return requests


def worker(code, requests):
    # Each run has a separate interpreter, imports, caches, OCR temp files and cwd.
    sys.path.insert(0, str(code))
    import cv2
    from PIL import Image
    import pytesseract
    import table_reader
    from poker_ai_pro import replay_cues
    from poker_ai_pro.calibration import H5_831, H5_ENCODED_SIZE
    from poker_ai_pro.live_panel_version import LIVE_PANEL_VERSION
    from poker_ai_pro.roi85 import CACHE
    for module in (table_reader, replay_cues):
        require(Path(module.__file__).resolve().is_relative_to(code), "Mixed source trees")
    cv2.setNumThreads(1)
    calls = Counter()
    def track(key, original):
        def wrapper(*args, **kwargs):
            calls[key] += 1
            t = perf_counter_ns()
            try:
                return original(*args, **kwargs)
            finally:
                calls["ns"] += perf_counter_ns()-t
        return wrapper
    for key in ("image_to_data", "image_to_string"):
        setattr(pytesseract, key, track(key, getattr(pytesseract, key)))
    runs = {}
    for case, job in requests.items():
        CACHE.clear()
        reader = replay_cues.ReplayVision(H5_831, None, None, (0, 0, *H5_ENCODED_SIZE),
                                         read_table_id=False, nickname_ocr=False)
        require(reader.ocr_available, "Missing local numeric OCR")
        cap = cv2.VideoCapture(job["video"])
        rows = []
        try:
            for i, stamp in job["frames"]:
                if cap.get(cv2.CAP_PROP_POS_FRAMES) != i:
                    require(cap.set(cv2.CAP_PROP_POS_FRAMES, i), "Seek failed")
                ok, bgr = cap.read()
                require(ok and cap.get(cv2.CAP_PROP_POS_FRAMES) == i+1 and bgr.shape[1::-1] == H5_ENCODED_SIZE,
                        (case, i))
                calls.clear()
                with Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)) as image:
                    tic = perf_counter_ns()
                    obs = reader.read(image, f"desktop:{i}", "desktop", stamp)
                    elapsed = perf_counter_ns()-tic
                values = {k: field.value if field and field.confidence >= .78 else None for k in FIELDS
                          for field in (obs.fields.get(k),)}
                values["status"] = obs.status
                exact = {k: digest([f.value, f.confidence, f.roi, f.reason]) for k, f in obs.fields.items()}
                rows.append(dict(frame=i, pixels=sha256(bgr.tobytes()).hexdigest(), ms=elapsed/1e6,
                                 data=calls["image_to_data"], string=calls["image_to_string"],
                                 ocr_ms=calls["ns"]/1e6, values=values, exact=exact))
        finally:
            cap.release()
        runs[case] = rows
    return dict(version=LIVE_PANEL_VERSION, runs=runs)


def stats(rows):
    times = sorted(r["ms"] for r in rows)
    return dict(n=len(rows), median_ms=round(median(times), 2),
                p95_ms=round(times[math.ceil(.95*len(times))-1], 2), max_ms=round(max(times), 2),
                total_ms=round(sum(times), 2), hz=round(1000*len(times)/sum(times), 3),
                image_to_data=sum(r["data"] for r in rows), image_to_string=sum(r["string"] for r in rows),
                ocr_ms=round(sum(r["ocr_ms"] for r in rows), 2))


def run(project, baseline, *, count=12, all_frames=False):
    require(1 <= count <= 600, "Continuous length must be 1..600")
    requests = select(project, count, all_frames)
    with TemporaryDirectory(prefix="profile89-") as tmp:
        scratch = Path(tmp).resolve()
        previous = scratch/"v88"
        previous.mkdir()
        manifest = restore(baseline, previous)
        def evaluate(code):
            p = subprocess.run([sys.executable, "-I", "-B", "-X", "utf8", str(Path(__file__).resolve()),
                                "--worker", str(code)], cwd=scratch, input=json.dumps(requests).encode(),
                               stdout=subprocess.PIPE, check=True, timeout=3600,
                               env=dict(os.environ, TEMP=tmp, TMP=tmp, TMPDIR=tmp))
            return json.loads(p.stdout)
        old = evaluate(previous)
        require(old["version"] == 88, "Expected the v88 backup")
        new = evaluate(HERE)
    differences, raw, runs = [], Counter(), {}
    for case, job in requests.items():
        left, right = old["runs"][case], new["runs"][case]
        for a, b, (index, _) in zip(left, right, job["frames"], strict=True):
            require(a["frame"] == b["frame"] == index and a["pixels"] == b["pixels"], (case, index))
            for key in a["values"]:
                if digest(a["values"][key]) != digest(b["values"][key]):
                    differences.append(dict(case=case, frame=index, key=key, old=a["values"][key], new=b["values"][key]))
            raw.update(k for k in set(a["exact"]) | set(b["exact"]) if a["exact"].get(k) != b["exact"].get(k))
        runs[case] = dict(source_sha256=job["sha256"], frames=[i for i, _ in job["frames"]],
                          first_ns=job["frames"][0][1], last_ns=job["frames"][-1][1],
                          baseline=stats(left), candidate=stats(right),
                          readings_sha256=[digest([r["values"] for r in rows]) for rows in (left, right)])
    summary = {}
    for mode in ("continuous", "sparse"):
        a, b = (stats([r for k, rows in data["runs"].items() if k.endswith(mode) for r in rows])
                for data in (old, new))
        summary[mode] = dict(baseline=a, candidate=b, speedup=round(a["total_ms"]/b["total_ms"], 3))
    return dict(scope="ReplayVision.read only, excluding decode, display and solver. Numeric OCR on, nickname OCR off. Agreement with v88 is not independent ground truth.",
                baseline=old["version"], candidate=new["version"], manifest_sha256=manifest, summary=summary,
                runs=runs, compared_fields=len(FIELDS)+1, differences=differences, raw_field_changes=raw)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        print(json.dumps(worker(Path(sys.argv[2]).resolve(), json.load(sys.stdin)), allow_nan=False))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("project", type=Path)
        parser.add_argument("baseline", type=Path, help="v88 release ZIP or extracted v88 tree")
        parser.add_argument("report", type=Path)
        parser.add_argument("--count", type=int, default=12)
        parser.add_argument("--all", action="store_true", help="407 eligible decision frames instead of 24")
        args = parser.parse_args()
        project, report = args.project.resolve(), args.report.resolve()
        require(report.suffix.lower() == ".json" and not report.is_relative_to(project), "Use a separate report")
        data = run(project, args.baseline.resolve(), count=args.count, all_frames=args.all)
        report.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf8")
        print(data["summary"], len(data["differences"]), data["raw_field_changes"])
        raise SystemExit(int(bool(data["differences"])))
