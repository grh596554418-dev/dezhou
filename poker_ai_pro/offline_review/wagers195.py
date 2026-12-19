"""Display-only recovery for compact H5 chip labels, without OCR or state mutation."""
from functools import lru_cache
from math import prod

import cv2
import numpy as np

from ..calibration import REFERENCE_SIZE
from ..h5_831 import COMPACT_WAGERS, crop, reconcile_wagers, table_geometry
from ..replay_evidence import compact_wager_options, compressed_wager_mask


def _options(region):
    return set(_cached(region.shape, region.tobytes()))


@lru_cache(maxsize=256)
def _cached(shape, pixels):
    region = np.frombuffer(pixels, np.uint8).reshape(shape)
    # The top edge can include the neighbouring seat's action banner. Keep
    # the central digit band and a margin for the glyph boundary detector.
    band = region[4:-2]
    if cv2.minMaxLoc(band[:, :, 2])[1] < 100:
        return (0,)
    # Compression and antialiasing obscure the yellow chroma. Explore a few
    # red thresholds, discarding truncated runs and non-contiguous digits.
    choices = set()
    longest = 0
    for threshold in (120, 140, 155, 160, 170):
        mask = compressed_wager_mask(band, threshold=threshold)
        if not mask.any():
            continue
        columns = np.flatnonzero(mask.any(axis=0))
        if (columns[0] == 0 or columns[-1] == mask.shape[1] - 1
                or np.max(np.diff(columns), initial=1) > 7):
            continue
        size = int((np.diff(columns) > 1).sum()) + 1
        if size < longest:
            continue
        if size > longest:
            choices.clear()
            longest = size
        choices.update(compact_wager_options(mask))
    return tuple(choices)


def _recover(canvas, total, collected, known):
    if table_geometry(canvas) != "compact":
        return None
    options = []
    for rect, amount in zip(COMPACT_WAGERS, known):
        choices = _options(crop(canvas, rect))
        if amount is not None:
            choices &= {amount}
        if not choices:
            return None
        options.append(choices)
    if prod(map(len, options)) > 4096:
        return None
    return reconcile_wagers(total, collected, options)


def _inputs(obs):
    """Read only current observations. A view must carry the original fields."""
    if isinstance(obs, dict):
        if (obs.get("status") != "ok" or obs.get("surface") != "table"
                or not obs.get("current") or obs.get("money_conflict")):
            return None
        pots = [obs["table"][key] for key in ("pot.total", "pot.collected")]
        bets = [row["bet"] for row in obs["seats"]]
        # The selection layer marks isolated bet candidates as conflicts
        # until the nine wagers agree. Only re-examine the raw unreconciled
        # case, never a verified amount disallowed by the ledger.
        if (len(bets) != 9 or any(item.get("frame") != obs["frame"] for item in pots + bets)
                or any(item.get("status") == "conflict" for item in pots)
                or any(item.get("status") == "conflict"
                       and item["raw"]["reason"] != "seat_amount_unreconciled" for item in bets)):
            return None
        pair = [item["raw"]["value"] if .78 <= item["raw"]["confidence"] <= 1
                and item["raw"]["value"] == item["value"] else None for item in pots]
        known = tuple(item["value"] if item.get("source", "frame") == "frame"
                      and item.get("evidence",obs["frame"]) == obs["frame"] else None for item in bets)
    else:
        if obs.status != "ok" or obs.fields["surface"].value != "table":
            return None
        pair = [obs.fields[key].value if .78 <= obs.fields[key].confidence <= 1 else None
                for key in ("pot.total", "pot.collected")]
        known = tuple(obs.fields[f"seat.{i}.bet"].value for i in range(1, 10))
    total, collected = pair
    if (type(total) is not int or type(collected) is not int or not 0 <= collected < total
            or None not in known or any(v is not None and (type(v) is not int or v < 0) for v in known)):
        return None
    return total, collected, known


def display_wagers(obs, frame):
    """Return nine raw-seat amounts or None, exclusively for the current UI.

    Accept an Observation or its table_readings view with the same capture's
    RGB PIL image, BGR source array, or normalized BGR canvas. Never fill a
    missing digit from pot arithmetic alone. The pot selects a *unique*
    combination among actual glyph matches.
    """
    if frame is None or obs is None:
        return None
    try:
        inputs = _inputs(obs)
        if inputs is None:
            return None
        if isinstance(frame, np.ndarray):
            if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
                return None
            canvas = frame if frame.shape[:2] == REFERENCE_SIZE[::-1] else cv2.resize(
                frame, REFERENCE_SIZE, interpolation=cv2.INTER_AREA)
        else:
            from ..vision import normalized
            canvas = normalized(frame)
        return _recover(canvas, *inputs)
    except (KeyError, IndexError, AttributeError, TypeError, ValueError, cv2.error):
        # A malformed or unavailable display crop must never interrupt capture.
        return None
