"""Read-only, zero-based H5 video frame / PNG crop comparison, JSON to stdout."""

import argparse
from contextlib import ExitStack, closing
from hashlib import sha256
import json
from pathlib import Path

from poker_ai_pro.calibration import H5_831, H5_ENCODED_SIZE
from poker_ai_pro.capture import CaptureError
from poker_ai_pro.inspection import offline_frames
from poker_ai_pro.money85 import KEYS, balanced, supplement
from poker_ai_pro.observation import Field
from poker_ai_pro.replay_cues import normalized
from poker_ai_pro.replay_evidence import recover_encoded_money, stack_candidates, supplemental_stack_candidates
from poker_ai_pro.vision import LegacyVision


SUPPORTED = (*KEYS, "squid.remaining", "hero.call_cost",
             *(f"seat.{seat}.{kind}" for kind in ("name", "stack") for seat in range(1, 10)))
COORDINATES = "source image pixels, top-left origin, x right, y down; [left, top, right, bottom), end excluded"


def comparison(template, candidate):
    if candidate is None:
        return "missing"
    if template is None:
        return "unverified"
    return "agree" if template == candidate else "conflict"


def review(image, index, fields, resources, jobs):
    reader = LegacyVision(H5_831, content_rect=(0, 0, *image.size), read_table_id=False)
    obs = reader.read(image, f"audit:{index}", "offline", 0)
    geo = obs.fields.get("layout.table_variant", Field()).value
    if obs.status != "ok" or geo not in ("compact", "full"):
        raise ValueError(f"frame {index}: " + (obs.status if obs.status != "ok" else "unconfirmed_layout"))
    frame = normalized(image)
    checked = dict(obs.fields)
    alternate = {}
    if any(key in KEYS for key in fields):
        # Always run this comparison, even when every amount was already confirmed.
        proposal = recover_encoded_money(frame, geo)
        alternate.update(balanced(proposal))
        if image.size == H5_ENCODED_SIZE and any(checked[k].value is None for k in KEYS):
            supplement(frame, geo, checked, proposal)
    if any(key.endswith(".stack") for key in fields):
        for source in (stack_candidates, supplemental_stack_candidates):
            for seat, amount in enumerate(source(frame, geo), 1):
                key = f"seat.{seat}.stack"
                if amount is not None:
                    alternate.setdefault(key, set()).add(amount)
    rows = []
    for key in fields:
        actual = obs.fields.get(key, Field())
        if actual.roi is None:
            raise ValueError(f"frame {index}: no calibrated ROI for {key}")
        x0, y0, x1, y1 = actual.roi
        if not (0 <= x0 < x1 <= image.width and 0 <= y0 < y1 <= image.height):
            raise ValueError(f"frame {index}: invalid ROI for {key}")
        crop = resources.enter_context(closing(image.crop(actual.roi)))
        rgb = resources.enter_context(closing(crop.convert("RGB")))
        line = f"{index}:{key}"
        kind = "name" if key.endswith(".name") else "number"
        raw = obs.fields.get(key + "_candidate", Field()).value
        template = actual.value if actual.value is not None else raw
        jobs.append((line, kind, rgb, template))
        candidate = alternate.get(key)
        choices = sorted(candidate) if isinstance(candidate, set) else []
        if choices:
            candidate = choices[0] if len(choices) == 1 else None
        disputed = checked.get("money85.proposal." + key, checked.get("money85.proposal." + key + "_candidate"))
        rows.append(dict(key=line, frame=index, field=key, kind=kind, geometry=geo,
                         source_size=image.size, crop_xyxy=actual.roi, rgb_sha256=sha256(rgb.tobytes()).hexdigest(),
                         value=actual.value, raw_candidate=raw, template=template, confidence=actual.confidence,
                         reason=actual.reason, candidate=candidate, stack_alternatives=choices,
                         comparison="conflict" if len(choices) > 1 else comparison(template, candidate),
                         checked_value=checked[key].value, dispute=disputed.reason if disputed else None))
    return rows


def audit(path, frames, fields, *, rapid=False, timeout=8.0):
    frames, fields = tuple(frames), tuple(fields)
    if (not frames or not fields or len(frames) * len(fields) > 64 or len(set(frames)) != len(frames)
            or len(set(fields)) != len(fields) or any(type(n) is not int or n < 0 for n in frames)
            or any(k not in SUPPORTED for k in fields)):
        raise ValueError("Choose distinct nonnegative frames and supported fields, up to 64 crops")
    rows, jobs = [], []
    with ExitStack() as resources:
        for index in frames:
            with closing(offline_frames(Path(path), index, 1)) as stream:
                item = next(stream, None)
                if item is None:
                    raise ValueError(f"frame {index}: unavailable")
                with closing(item[2]) as image:
                    rows.extend(review(image, index, fields, resources, jobs))
        result = dict(status="ok", coordinates=COORDINATES, frame_index_base=0, rows=rows,
                      conflicts=[r["key"] for r in rows if r["comparison"] == "conflict"])
        if rapid:
            from poker_ai_pro.rapid85 import compare

            result["rapid"] = compare(jobs, timeout=timeout)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--frames", default="0", help="zero-based, e.g. 126,312")
    parser.add_argument("--fields", default="pot.total,pot.collected", help="comma separated: " + ", ".join(SUPPORTED))
    parser.add_argument("--rapid", action="store_true", help="also compare via isolated optional RapidOCR")
    parser.add_argument("--timeout", type=float, default=8., help="RapidOCR timeout in seconds")
    args = parser.parse_args()
    try:
        report = audit(args.video, (int(i) for i in args.frames.split(",")),
                       (k.strip() for k in args.fields.split(",")), rapid=args.rapid, timeout=args.timeout)
    except (CaptureError, OSError, ValueError) as exc:
        print(json.dumps(dict(status="error", error=str(exc)), ensure_ascii=False))
        return 2
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))
    return int(args.rapid and report["rapid"]["status"] != "ok")


if __name__ == "__main__":
    raise SystemExit(main())

